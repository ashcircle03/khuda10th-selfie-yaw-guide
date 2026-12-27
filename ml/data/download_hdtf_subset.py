"""Download MediaPipe models and a public portrait video subset (HDTF / fallbacks) to local disk.

Designed strictly for Slurm compute nodes (writes only to node-local directories).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import cv2

MEDIAPIPE_MODELS: dict[str, str] = {
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task"
    ),
    "blaze_face_short_range.tflite": (
        "https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
    ),
}

PRIMARY_HDTF_REPOS: tuple[str, ...] = (
    "global-optima-research/HDTF",
    "Guangtian/HDTF",
)

FALLBACK_SEARCH_QUERIES: tuple[str, ...] = (
    "HDTF",
    "talking head",
    "VFHQ",
    "CelebV",
)

ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz")
MAX_ARCHIVE_BYTES = 8 * 1024 * 1024 * 1024  # 8 GB
EXCLUDED_ARCHIVE_TOKENS = (
    "pose",
    "audio",
    "tensor",
    "mask",
    "landmark",
    "skeleton",
    "flow",
    "depth",
    "latent",
    "emb",
)
SPEAKER_PREFIX_RE = re.compile(r"^(RD_Radio\d+|WDA_[A-Za-z0-9]+|WRA_[A-Za-z0-9]+)")


def download_mediapipe_models(models_dir: Path) -> dict[str, str]:
    models_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for filename, url in MEDIAPIPE_MODELS.items():
        dst = models_dir / filename
        if not dst.is_file() or dst.stat().st_size == 0:
            tmp = dst.with_suffix(dst.suffix + ".part")
            print(f"Downloading {filename} from {url}")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(dst)
        paths[filename] = str(dst)
    return paths


def is_rgb_video_archive(filename: str) -> bool:
    low = filename.lower()
    if not low.endswith(ARCHIVE_SUFFIXES):
        return False
    stem = Path(low).name
    return not any(tok in stem for tok in EXCLUDED_ARCHIVE_TOKENS)


def _archive_priority(rfilename: str, size: int | None) -> tuple[int, int]:
    low = Path(rfilename).name.lower()
    # Prefer full-length video archives over short clips
    if "video" in low:
        rank = 0
    elif "clip" in low:
        rank = 1
    else:
        rank = 2
    return (rank, int(size or MAX_ARCHIVE_BYTES))


def is_valid_video(video_path: Path, min_frames: int = 30) -> bool:
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return False
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if w < 128 or h < 128:
            return False
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frame_count >= min_frames:
            return True
        # Some containers report 0 for CAP_PROP_FRAME_COUNT; probe sequentially
        seen = 0
        while seen < min_frames:
            ok, _ = cap.read()
            if not ok:
                break
            seen += 1
        return seen >= min_frames
    finally:
        cap.release()


def speaker_key(path_str: str) -> str:
    stem = Path(path_str).stem
    m = SPEAKER_PREFIX_RE.match(stem)
    if m:
        return m.group(1)
    parts = stem.split("_")
    return "_".join(parts[:2]) if len(parts) >= 2 else stem


def order_files_for_diversity(files: list[str]) -> list[str]:
    """Order video files so unique speaker prefixes are downloaded before duplicate clips."""
    first_pass: list[str] = []
    overflow: list[str] = []
    seen_speakers: set[str] = set()
    for f in sorted(files):
        key = speaker_key(f)
        if key not in seen_speakers:
            seen_speakers.add(key)
            first_pass.append(f)
        else:
            overflow.append(f)
    return first_pass + overflow


def _candidate_repos(api: object) -> list[str]:
    seen: set[str] = set()
    candidates: list[str] = []

    def _add(repo_id: str) -> None:
        if repo_id and repo_id not in seen:
            seen.add(repo_id)
            candidates.append(repo_id)

    for repo in PRIMARY_HDTF_REPOS:
        _add(repo)

    for query in FALLBACK_SEARCH_QUERIES:
        try:
            datasets = api.list_datasets(search=query, limit=25)  # type: ignore[attr-defined]
        except Exception as exc:
            print(f"Warning: list_datasets(search={query!r}) failed: {exc}")
            continue
        for ds in datasets:
            if getattr(ds, "private", False) or getattr(ds, "gated", False):
                continue
            _add(str(ds.id))
    return candidates


def _extract_mp4s_from_archive(
    archive_path: Path,
    videos_dir: Path,
    max_needed: int,
    min_frames: int,
) -> int:
    extracted = 0
    tmp_extract = videos_dir / "_archive_tmp"
    if tmp_extract.exists():
        shutil.rmtree(tmp_extract)
    tmp_extract.mkdir(parents=True, exist_ok=True)
    try:
        if archive_path.name.endswith(".zip"):
            with zipfile.ZipFile(archive_path) as zf:
                mp4_members = [
                    m
                    for m in zf.namelist()
                    if m.lower().endswith(".mp4") and not m.startswith("__")
                ]
                for m in order_files_for_diversity(mp4_members)[: max_needed * 2]:
                    target_name = Path(m).name
                    dst = videos_dir / target_name
                    if dst.exists():
                        continue
                    out_p = Path(zf.extract(m, path=tmp_extract))
                    if is_valid_video(out_p, min_frames=min_frames):
                        shutil.move(str(out_p), str(dst))
                        extracted += 1
                    else:
                        out_p.unlink(missing_ok=True)
                    if extracted >= max_needed:
                        break
        else:
            with tarfile.open(archive_path) as tf:
                mp4_infos = [
                    m
                    for m in tf.getmembers()
                    if m.isfile() and m.name.lower().endswith(".mp4")
                ]
                by_name = {m.name: m for m in mp4_infos}
                for name in order_files_for_diversity(list(by_name.keys()))[: max_needed * 2]:
                    info = by_name[name]
                    dst = videos_dir / Path(name).name
                    if dst.exists():
                        continue
                    fobj = tf.extractfile(info)
                    if fobj is None:
                        continue
                    with dst.open("wb") as fout:
                        shutil.copyfileobj(fobj, fout)
                    if is_valid_video(dst, min_frames=min_frames):
                        extracted += 1
                    else:
                        dst.unlink(missing_ok=True)
                    if extracted >= max_needed:
                        break
    finally:
        shutil.rmtree(tmp_extract, ignore_errors=True)
    return extracted


def download_portrait_videos(
    videos_dir: Path,
    max_videos: int = 250,
    min_frames: int = 30,
) -> tuple[str, int]:
    from huggingface_hub import HfApi, hf_hub_download

    videos_dir.mkdir(parents=True, exist_ok=True)
    existing = [p for p in videos_dir.glob("*.mp4") if is_valid_video(p, min_frames=min_frames)]
    if len(existing) >= max_videos:
        return "local_existing", len(existing)

    api = HfApi()
    candidates = _candidate_repos(api)
    min_required = min(5, max_videos)
    dl_cache = videos_dir / "_hf_tmp"

    for repo_id in candidates:
        try:
            info = api.dataset_info(repo_id, files_metadata=True)
        except Exception as exc:
            print(f"Skipping repo {repo_id}: dataset_info failed ({exc})")
            continue
        if getattr(info, "gated", False) or getattr(info, "private", False):
            continue

        siblings = getattr(info, "siblings", None) or []
        mp4_files = [
            s.rfilename for s in siblings if s.rfilename.lower().endswith(".mp4")
        ]
        archive_files = [
            s
            for s in siblings
            if is_rgb_video_archive(s.rfilename)
            and (s.size is None or s.size <= MAX_ARCHIVE_BYTES)
        ]

        if not mp4_files and not archive_files:
            continue

        print(
            f"Probing {repo_id}: {len(mp4_files)} mp4 files, "
            f"{len(archive_files)} rgb video archives (<=8GB)"
        )
        valid_count = len(existing)

        if mp4_files:
            ordered = order_files_for_diversity(mp4_files)
            consecutive_failures = 0
            for rel_path in ordered:
                if valid_count >= max_videos:
                    break
                dst = videos_dir / Path(rel_path).name
                if dst.is_file() and is_valid_video(dst, min_frames=min_frames):
                    continue
                try:
                    downloaded = Path(
                        hf_hub_download(
                            repo_id=repo_id,
                            repo_type="dataset",
                            filename=rel_path,
                            local_dir=str(dl_cache),
                        )
                    )
                    if is_valid_video(downloaded, min_frames=min_frames):
                        shutil.move(str(downloaded), str(dst))
                        valid_count += 1
                        consecutive_failures = 0
                        if valid_count % 20 == 0 or valid_count == max_videos:
                            print(f"[{repo_id}] valid videos: {valid_count}/{max_videos}")
                    else:
                        downloaded.unlink(missing_ok=True)
                except Exception as exc:
                    consecutive_failures += 1
                    print(f"Warning: failed {repo_id}/{rel_path}: {exc}")
                    if consecutive_failures >= 5 and valid_count == len(existing):
                        break
            shutil.rmtree(dl_cache, ignore_errors=True)
            if valid_count >= min_required:
                return repo_id, valid_count

        if archive_files and valid_count < min_required:
            for s in sorted(archive_files, key=lambda x: _archive_priority(x.rfilename, x.size)):
                if valid_count >= max_videos:
                    break
                try:
                    print(f"Downloading archive {repo_id}/{s.rfilename} (size={s.size})")
                    arc_path = Path(
                        hf_hub_download(
                            repo_id=repo_id,
                            repo_type="dataset",
                            filename=s.rfilename,
                            local_dir=str(dl_cache),
                        )
                    )
                    added = _extract_mp4s_from_archive(
                        arc_path,
                        videos_dir=videos_dir,
                        max_needed=max_videos - valid_count,
                        min_frames=min_frames,
                    )
                    arc_path.unlink(missing_ok=True)
                    valid_count += added
                    print(f"[{repo_id}] extracted {added} valid videos (total={valid_count})")
                except Exception as exc:
                    print(f"Warning: archive {repo_id}/{s.rfilename} failed: {exc}")
            shutil.rmtree(dl_cache, ignore_errors=True)
            if valid_count >= min_required:
                return repo_id, valid_count

        existing = [p for p in videos_dir.glob("*.mp4") if is_valid_video(p, min_frames=min_frames)]

    raise RuntimeError(
        f"Could not download at least {min_required} valid portrait videos "
        "from any public HuggingFace repo."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download MediaPipe models and HDTF video subset.")
    parser.add_argument("--videos-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--max-videos", type=int, default=250)
    parser.add_argument("--min-frames", type=int, default=30)
    args = parser.parse_args()

    model_paths = download_mediapipe_models(args.models_dir)
    repo_id, count = download_portrait_videos(
        videos_dir=args.videos_dir,
        max_videos=args.max_videos,
        min_frames=args.min_frames,
    )
    total_bytes = sum(p.stat().st_size for p in args.videos_dir.glob("*.mp4"))
    summary = {
        "repo_id": repo_id,
        "videos_downloaded": count,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "landmarker_path": model_paths["face_landmarker.task"],
        "detector_path": model_paths["blaze_face_short_range.tflite"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
