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


def test_image_only_linear_ridge_head_flip_equiv_and_roundtrip(tmp_path: Path) -> None:
    backbone = DeterministicMockBackbone(embed_dim=16)
    cfg = RankerConfig(
        model_version="v3_linear_test",
        mode="image_only",
        backbone_type="siglip",
        crop_mode="aligned_160",
        embed_dim=16,
        head_hidden_dim=0,
    )
    model = YawSiameseRanker(config=cfg, backbone=backbone)
    model.eval()
    rng = torch.Generator().manual_seed(11)
    imgs = torch.rand((5, 3, 32, 32), generator=rng)
    yaws_a = torch.tensor([-35.0, -15.0, 0.0, 15.0, 35.0])
    yaws_b = torch.zeros(5)

    with torch.no_grad():
        s_a = model.score_images(imgs, yaws_a)
        s_b = model.score_images(imgs, yaws_b)
        s_flip = model.score_images(torch.flip(imgs, dims=[-1]), -yaws_a)

    # Pose-shortcut free: changing yaw does NOT alter score at all
    assert torch.allclose(s_a, s_b, atol=1e-6)
    # Exact mathematical flip equivariance
    assert float(torch.max(torch.abs(s_a - s_flip)).item()) <= 1e-5

    art_dir = tmp_path / "v3_linear"
    model.save_artifact(art_dir)
    reloaded = YawSiameseRanker.load_artifact(art_dir, device="cpu", backbone=backbone)
    assert reloaded.config.mode == "image_only"
    assert reloaded.config.head_hidden_dim == 0
    assert reloaded.config.crop_mode == "aligned_160"
    with torch.no_grad():
        s_reload = reloaded.score_images(imgs, yaws_a)
    assert torch.allclose(s_a, s_reload, atol=1e-6)


def test_aligned_crop_modes_and_build_cropper_errors() -> None:
    import numpy as np
    import pytest

    from shared.features.face_crop import align_crop_from_landmarks, build_cropper

    img = np.full((240, 240, 3), 210, dtype=np.uint8)
    # Draw synthetic dark face ellipse + varied brightness
    img[60:180, 70:170] = [180, 140, 120]
    img[60:180, 120:170] = [110, 85, 70]

    # Synthetic 468 landmarks arranged in a tilted face grid
    rng = np.random.default_rng(0)
    xs = rng.uniform(75, 165, size=468)
    ys = rng.uniform(65, 175, size=468)
    pts = np.stack([xs, ys], axis=1)
    pts[[33, 133, 159, 145]] = np.array([[95, 100], [105, 102], [100, 98], [100, 104]])
    pts[[263, 362, 386, 374]] = np.array([[145, 106], [135, 105], [140, 103], [140, 108]])

    c_plain = align_crop_from_landmarks(img, pts, crop_mode="aligned_160", image_size=224)
    c_mask = align_crop_from_landmarks(img, pts, crop_mode="aligned_160_masked", image_size=224)
    c_lum = align_crop_from_landmarks(img, pts, crop_mode="aligned_160_lumnorm", image_size=224)
    assert c_plain.shape == c_mask.shape == c_lum.shape == (224, 224, 3)
    # Corner pixel in masked mode is neutral gray ~128
    assert np.all(np.abs(c_mask[0, 0].astype(int) - 128) <= 2)
    # Lum-normalized crop changes pixels inside the face hull
    assert not np.array_equal(c_plain, c_lum)

    with pytest.raises(ValueError, match="Unsupported aligned crop_mode"):
        align_crop_from_landmarks(img, pts, crop_mode="bad_mode")
    with pytest.raises(ValueError, match="Unsupported crop_mode"):
        build_cropper(crop_mode="bad_mode")

    c_bf = build_cropper(crop_mode="blazeface_135", image_size=224)
    assert c_bf.image_size == 224


def test_clip_dinov2_encode_images_and_aligned_cropper_mock(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import types

    import numpy as np
    import pytest

    from shared.features.face_crop import AlignedFaceCropper, build_cropper
    from shared.model.siamese_ranker import CLIPBackbone, DINOv2Backbone, build_backbone

    class _FakeCLIP(torch.nn.Module):
        config = types.SimpleNamespace(projection_dim=8)

        def forward(self, pixel_values):
            return types.SimpleNamespace(image_embeds=torch.ones((pixel_values.shape[0], 8)))

    class _FakeDINO(torch.nn.Module):
        config = types.SimpleNamespace(hidden_size=4)

        def forward(self, pixel_values):
            return types.SimpleNamespace(
                last_hidden_state=torch.ones((pixel_values.shape[0], 5, 4))
            )

    import transformers

    monkeypatch.setattr(
        transformers.CLIPVisionModelWithProjection,
        "from_pretrained",
        staticmethod(lambda *_a, **_kw: _FakeCLIP()),
    )
    monkeypatch.setattr(
        transformers.AutoModel,
        "from_pretrained",
        staticmethod(lambda *_a, **_kw: _FakeDINO()),
    )
    x = torch.rand((2, 3, 224, 224))
    clip_bb = build_backbone("clip", "dummy/clip", freeze=True)
    dino_bb = build_backbone("dinov2", "dummy/dino", freeze=True)
    assert isinstance(clip_bb, CLIPBackbone)
    assert isinstance(dino_bb, DINOv2Backbone)
    assert clip_bb.encode_images(x).shape == (2, 8)
    assert dino_bb.encode_images(x).shape == (2, 8)
    assert torch.allclose(clip_bb.encode_images(x).norm(dim=-1), torch.ones(2), atol=1e-5)
    assert torch.allclose(dino_bb.encode_images(x).norm(dim=-1), torch.ones(2), atol=1e-5)

    with pytest.raises(ValueError, match="crop_mode must be one of"):
        AlignedFaceCropper(model_path=tmp_path / "missing.task", crop_mode="invalid")

    monkeypatch.delenv("MEDIAPIPE_LANDMARKER_MODEL_PATH", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="MEDIAPIPE_LANDMARKER_MODEL_PATH"):
        build_cropper(crop_mode="aligned_160", image_size=224)

    # Mock AlignedFaceCropper instance to exercise crop() & close()
    class _FakeLM:
        def __init__(self, landmarks):
            self._landmarks = landmarks
            self.closed = False

        def detect(self, _img):
            return types.SimpleNamespace(face_landmarks=self._landmarks)

        def close(self):
            self.closed = True

    cropper = AlignedFaceCropper.__new__(AlignedFaceCropper)
    cropper._mp = types.SimpleNamespace(
        ImageFormat=types.SimpleNamespace(SRGB=1),
        Image=lambda image_format, data: data,
    )
    cropper.crop_mode = "aligned_160"
    cropper.crop_margin = 1.6
    cropper.image_size = 64
    cropper._landmarker = _FakeLM([])
    rgb = np.full((120, 120, 3), 180, dtype=np.uint8)
    assert cropper.crop(rgb) is None

    pts = [
        types.SimpleNamespace(x=0.3 + (i % 20) * 0.02, y=0.25 + (i // 20) * 0.02)
        for i in range(468)
    ]
    cropper._landmarker = _FakeLM([pts])
    out = cropper.crop(rgb)
    assert out is not None and out.shape == (64, 64, 3)
    cropper.close()
    assert cropper._landmarker.closed

    # Exercise image_only missing embedding error & pose_only / image_yaw paths
    from shared.model.siamese_ranker import YawSiameseRanker
    from shared.schemas.api_v1 import RankerConfig

    img_only = YawSiameseRanker(
        config=RankerConfig(mode="image_only", embed_dim=8, head_hidden_dim=0)
    )
    with pytest.raises(ValueError, match="image_only"):
        img_only.score_embeddings(None, None, torch.zeros(1))
    img_yaw = YawSiameseRanker(
        config=RankerConfig(mode="image_yaw", embed_dim=8, head_hidden_dim=8)
    )
    with pytest.raises(ValueError, match="pose_only"):
        img_yaw.score_embeddings(None, None, torch.zeros(1))
