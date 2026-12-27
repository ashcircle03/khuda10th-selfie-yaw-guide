"""Unit tests for structurally symmetrized YawSiameseRanker and artifact round-trip."""

from __future__ import annotations

from pathlib import Path

import torch

from shared.model.siamese_ranker import YawSiameseRanker, bradley_terry_loss
from shared.schemas.api_v1 import CanonicalConfig, RankerConfig
from tests.conftest import DeterministicMockBackbone


def test_structural_flip_equivariance_exact(mock_ranker: YawSiameseRanker) -> None:
    rng = torch.Generator().manual_seed(7)
    imgs = torch.rand((6, 3, 64, 64), generator=rng)
    yaws = torch.tensor([-25.0, -15.0, -5.0, 0.0, 12.5, 28.0])

    with torch.no_grad():
        s_orig = mock_ranker.score_images(imgs, yaws)
        s_flip = mock_ranker.score_images(torch.flip(imgs, dims=[-1]), -yaws)

    max_diff = float(torch.max(torch.abs(s_orig - s_flip)).item())
    assert max_diff <= 1e-5


def test_pose_only_mode_and_artifact_save_load(
    tmp_path: Path,
    canonical_config: CanonicalConfig,
) -> None:
    cfg = RankerConfig(
        model_version="pose_only_v1",
        mode="pose_only",
        image_size=canonical_config.image_size,
        embed_dim=16,
        head_hidden_dim=16,
    )
    model = YawSiameseRanker(config=cfg, backbone=None)
    model.eval()
    yaws = torch.tensor([-20.0, 0.0, 20.0])
    with torch.no_grad():
        s1 = model(torch.zeros((3, 3, 16, 16)), yaws)
    assert s1.shape == (3,)
    # Pose-only is also structurally reflection-symmetric: s(-20) == s(+20)
    assert abs(float((s1[0] - s1[2]).detach().item())) <= 1e-5

    art_dir = tmp_path / "bundle"
    model.save_artifact(art_dir)
    reloaded = YawSiameseRanker.load_artifact(art_dir, device="cpu", load_backbone=False)
    with torch.no_grad():
        s2 = reloaded.score_images(torch.zeros((3, 3, 16, 16)), yaws)
    assert torch.allclose(s1, s2, atol=1e-6)


def test_face_crop_padding_and_none_backend() -> None:
    import numpy as np

    from shared.features.face_crop import FaceBox, FaceCropper, crop_square_with_padding

    img = np.full((100, 120, 3), 200, dtype=np.uint8)
    # Box near top-left corner forces constant black padding on top and left
    cropped = crop_square_with_padding(img, box=FaceBox(x=0, y=0, w=60, h=60), image_size=224)
    assert cropped.shape == (224, 224, 3)
    assert int(cropped[0, 0].sum()) == 0

    class _NoneBackend:
        def detect_largest_face(self, rgb_image: np.ndarray) -> FaceBox | None:
            return None

    cropper = FaceCropper(backend=_NoneBackend(), crop_margin=1.35, image_size=224)
    assert cropper.crop(img) is None


def test_eval_pairwise_detailed_scores_exact_ties_as_half() -> None:
    from ml.train.train_eval import eval_pairwise_detailed

    cfg = RankerConfig(model_version="pose_only_tie_test", mode="pose_only", head_hidden_dim=16)
    model = YawSiameseRanker(config=cfg, backbone=None)
    pairs = [
        {"img_a": "a", "img_b": "b", "yaw_a": -20.0, "yaw_b": 20.0, "y_soft": 1.0},
        {"img_a": "c", "img_b": "d", "yaw_a": -15.0, "yaw_b": 15.0, "y_soft": 0.0},
    ]
    res = eval_pairwise_detailed(model, pairs, emb_cache=None, device=torch.device("cpu"))
    assert res["acc"] == 0.5
    assert res["correct"] == 1.0
    assert res["total"] == 2


def test_bradley_terry_loss_with_soft_ties_backpropagates() -> None:
    backbone = DeterministicMockBackbone(embed_dim=16)
    cfg = RankerConfig(embed_dim=16, head_hidden_dim=16)
    model = YawSiameseRanker(config=cfg, backbone=backbone)
    imgs_a = torch.rand((4, 3, 32, 32))
    imgs_b = torch.rand((4, 3, 32, 32))
    yaws_a = torch.tensor([-20.0, -10.0, 10.0, 20.0])
    yaws_b = torch.tensor([20.0, 10.0, -10.0, -20.0])
    y_soft = torch.tensor([1.0, 0.5, 0.0, 0.5])

    sa = model.score_images(imgs_a, yaws_a)
    sb = model.score_images(imgs_b, yaws_b)
    loss = bradley_terry_loss(sa, sb, y_soft)
    loss.backward()
    grads = [p.grad for p in model.head.parameters() if p.grad is not None]
    assert len(grads) > 0
