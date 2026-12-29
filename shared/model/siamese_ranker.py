"""Structurally reflection-symmetrized Siamese Pairwise Yaw Ranker."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from shared.schemas.api_v1 import RankerConfig

PI_OVER_6 = math.pi / 6.0


class ImageBackbone(Protocol):
    embed_dim: int

    def encode_images(self, images_rgb_01: torch.Tensor) -> torch.Tensor:
        """Encode (B, 3, H, W) float tensor in [0, 1] -> L2-normalized (B, D) tensor."""
        ...


class SigLIPBackbone(nn.Module):
    """Frozen (by default) google/siglip-base-patch16-224 vision encoder."""

    def __init__(self, backbone_id: str = "google/siglip-base-patch16-224", freeze: bool = True):
        super().__init__()
        from transformers import SiglipVisionModel

        self.vision_model = SiglipVisionModel.from_pretrained(backbone_id, use_safetensors=True)
        self.embed_dim = int(self.vision_model.config.hidden_size)
        if freeze:
            for p in self.vision_model.parameters():
                p.requires_grad = False
            self.vision_model.eval()

    def encode_images(self, images_rgb_01: torch.Tensor) -> torch.Tensor:
        # SigLIP normalization: mean=0.5, std=0.5 -> [-1, 1]
        pixel_values = (images_rgb_01 - 0.5) / 0.5
        out = self.vision_model(pixel_values=pixel_values)
        feats = out.pooler_output
        return F.normalize(feats, p=2, dim=-1)


class CLIPBackbone(nn.Module):
    """Frozen (by default) CLIP vision encoder with projection (e.g. LAION ViT-B/16)."""

    def __init__(
        self,
        backbone_id: str = "openai/clip-vit-large-patch14",
        freeze: bool = True,
    ) -> None:
        super().__init__()
        from transformers import CLIPVisionModelWithProjection

        self.vision_model = CLIPVisionModelWithProjection.from_pretrained(
            backbone_id, use_safetensors=True
        )
        self.embed_dim = int(self.vision_model.config.projection_dim)
        self.register_buffer(
            "_mean",
            torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_std",
            torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1),
            persistent=False,
        )
        if freeze:
            for p in self.vision_model.parameters():
                p.requires_grad = False
            self.vision_model.eval()

    def encode_images(self, images_rgb_01: torch.Tensor) -> torch.Tensor:
        dev, dt = images_rgb_01.device, images_rgb_01.dtype
        mean = self._mean.to(device=dev, dtype=dt)
        std = self._std.to(device=dev, dtype=dt)
        pixel_values = (images_rgb_01 - mean) / std
        out = self.vision_model(pixel_values=pixel_values)
        feats = out.image_embeds
        return F.normalize(feats, p=2, dim=-1)


class DINOv2Backbone(nn.Module):
    """Frozen (by default) DINOv2 ViT returning L2-normalized [CLS, patch_mean]."""

    def __init__(self, backbone_id: str = "facebook/dinov2-base", freeze: bool = True) -> None:
        super().__init__()
        from transformers import AutoModel

        self.vision_model = AutoModel.from_pretrained(backbone_id, use_safetensors=True)
        self.embed_dim = int(self.vision_model.config.hidden_size) * 2
        self.register_buffer(
            "_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
            persistent=False,
        )
        if freeze:
            for p in self.vision_model.parameters():
                p.requires_grad = False
            self.vision_model.eval()

    def encode_images(self, images_rgb_01: torch.Tensor) -> torch.Tensor:
        dev, dt = images_rgb_01.device, images_rgb_01.dtype
        mean = self._mean.to(device=dev, dtype=dt)
        std = self._std.to(device=dev, dtype=dt)
        pixel_values = (images_rgb_01 - mean) / std
        out = self.vision_model(pixel_values=pixel_values)
        tokens = out.last_hidden_state
        cls_tok = tokens[:, 0]
        patch_mean = tokens[:, 1:].mean(dim=1)
        feats = torch.cat([cls_tok, patch_mean], dim=-1)
        return F.normalize(feats, p=2, dim=-1)


def build_backbone(backbone_type: str, backbone_id: str, freeze: bool = True) -> nn.Module:
    if backbone_type == "siglip":
        return SigLIPBackbone(backbone_id=backbone_id, freeze=freeze)
    if backbone_type == "clip":
        return CLIPBackbone(backbone_id=backbone_id, freeze=freeze)
    if backbone_type == "dinov2":
        return DINOv2Backbone(backbone_id=backbone_id, freeze=freeze)
    raise ValueError(f"Unsupported backbone_type: {backbone_type}")


def encode_pose_features(yaws_deg: torch.Tensor) -> torch.Tensor:
    """Map yaw_deg (B,) -> normalized [yaw_rad / (pi/6), |yaw_rad| / (pi/6)] of shape (B, 2)."""
    yaw_rad = yaws_deg * (math.pi / 180.0)
    yaw_norm = yaw_rad / PI_OVER_6
    return torch.stack([yaw_norm, torch.abs(yaw_norm)], dim=-1)


def rgb_numpy_batch_to_tensor(images_rgb: list[np.ndarray], device: torch.device) -> torch.Tensor:
    """Convert list of (H, W, 3) uint8 RGB arrays to (B, 3, H, W) float32 tensor in [0, 1]."""
    arr = np.stack(images_rgb, axis=0).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
    return tensor.to(device)


class YawSiameseRanker(nn.Module):
    """Structurally reflection-symmetrized ranker: s_tilde(I, y) = 0.5 * (h(I, y) + h(flip(I), -y)).

    Guarantees exact mathematical Flip Equivariance |s_tilde(I, y) - s_tilde(hflip(I), -y)| == 0
    without any soft penalty hyperparameter tuning.
    """

    def __init__(self, config: RankerConfig, backbone: nn.Module | None = None) -> None:
        super().__init__()
        self.config = config
        self.backbone = backbone

        if config.mode == "pose_only":
            in_dim = 2
        elif config.mode == "image_only":
            in_dim = config.embed_dim
        else:
            in_dim = config.embed_dim + 2

        if config.head_hidden_dim == 0:
            self.head: nn.Module = nn.Linear(in_dim, 1)
        else:
            self.head = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, config.head_hidden_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.head_hidden_dim, 1),
            )

    def _raw_score(self, emb: torch.Tensor | None, yaws_deg: torch.Tensor) -> torch.Tensor:
        if self.config.mode == "pose_only":
            x = encode_pose_features(yaws_deg)
        elif self.config.mode == "image_only":
            if emb is None:
                raise ValueError("Image embeddings are required when mode == 'image_only'")
            x = emb
        else:
            if emb is None:
                raise ValueError("Image embeddings are required when mode != 'pose_only'")
            x = torch.cat([emb, encode_pose_features(yaws_deg)], dim=-1)
        return self.head(x).squeeze(-1)

    def score_embeddings(
        self,
        emb: torch.Tensor | None,
        emb_flipped: torch.Tensor | None,
        yaws_deg: torch.Tensor,
    ) -> torch.Tensor:
        """Fast path for cached-embedding training and batched inference."""
        s_orig = self._raw_score(emb, yaws_deg)
        s_flip = self._raw_score(emb_flipped, -yaws_deg)
        return 0.5 * (s_orig + s_flip)

    def score_images(self, images_rgb_01: torch.Tensor, yaws_deg: torch.Tensor) -> torch.Tensor:
        """End-to-end scoring from (B, 3, H, W) float [0, 1] RGB tensors and yaw_deg (B,)."""
        if self.config.mode == "pose_only":
            return self.score_embeddings(None, None, yaws_deg)
        if self.backbone is None:
            raise RuntimeError("Backbone is not attached; call with backbone or score_embeddings()")

        images_flipped = torch.flip(images_rgb_01, dims=[-1])
        batch_size = images_rgb_01.shape[0]
        both = torch.cat([images_rgb_01, images_flipped], dim=0)

        if self.config.freeze_backbone:
            with torch.no_grad():
                both_emb = self.backbone.encode_images(both)
        else:
            both_emb = self.backbone.encode_images(both)

        emb, emb_flipped = both_emb[:batch_size], both_emb[batch_size:]
        return self.score_embeddings(emb, emb_flipped, yaws_deg)

    def forward(self, images_rgb_01: torch.Tensor, yaws_deg: torch.Tensor) -> torch.Tensor:
        return self.score_images(images_rgb_01, yaws_deg)

    def save_artifact(self, artifact_dir: str | Path) -> None:
        out = Path(artifact_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(
            self.config.model_dump_json(indent=2),
            encoding="utf-8",
        )
        torch.save({"head": self.head.state_dict()}, out / "weights.pt")

    @classmethod
    def load_artifact(
        cls,
        artifact_dir: str | Path,
        device: torch.device | str = "cpu",
        backbone: nn.Module | None = None,
        load_backbone: bool = True,
    ) -> YawSiameseRanker:
        src = Path(artifact_dir)
        config = RankerConfig.model_validate(
            json.loads((src / "config.json").read_text(encoding="utf-8"))
        )
        resolved_backbone = backbone
        if resolved_backbone is None and load_backbone and config.mode != "pose_only":
            resolved_backbone = build_backbone(
                backbone_type=config.backbone_type,
                backbone_id=config.backbone_id,
                freeze=config.freeze_backbone,
            )
        model = cls(config=config, backbone=resolved_backbone)
        state = torch.load(src / "weights.pt", map_location=device, weights_only=True)
        model.head.load_state_dict(state["head"])
        model.to(device)
        model.eval()
        return model


def bradley_terry_loss(
    score_a: torch.Tensor,
    score_b: torch.Tensor,
    y_soft: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Pairwise Bradley-Terry BCE loss supporting soft tie labels y_soft in [0, 1]."""
    logits = (score_a - score_b) / temperature
    return F.binary_cross_entropy_with_logits(logits, y_soft)
