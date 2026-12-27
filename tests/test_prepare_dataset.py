"""Unit tests for Phase 1 identity splitting and bucket assignment."""

from __future__ import annotations

from ml.data.extract_video_yaw import assign_bucket, canonical_person_id, split_identities


def test_split_identities_zero_overlap_and_deterministic() -> None:
    ids = [f"person_{i:03d}" for i in range(40)]
    tr1, va1, te1 = split_identities(ids, seed=42)
    tr2, va2, te2 = split_identities(ids, seed=42)
    assert (tr1, va1, te1) == (tr2, va2, te2)
    assert set(tr1).isdisjoint(va1)
    assert set(tr1).isdisjoint(te1)
    assert set(va1).isdisjoint(te1)
    assert len(tr1) + len(va1) + len(te1) == len(ids)


def test_split_identities_groups_multi_video_speakers_without_leakage() -> None:
    assert canonical_person_id("WRA_RandPaul1_000") == "WRA_RandPaul"
    assert canonical_person_id("WRA_RandPaul2_000") == "WRA_RandPaul"
    assert canonical_person_id("RD_Radio11_001") == "RD_Radio11"
    ids = [
        "WRA_RandPaul1_000",
        "WRA_RandPaul2_000",
        "RD_Radio11_000",
        "RD_Radio11_001",
    ] + [f"WDA_Person{chr(65 + i)}_000" for i in range(12)]
    tr, va, te = split_identities(ids, seed=42)
    tr_p = {canonical_person_id(x) for x in tr}
    va_p = {canonical_person_id(x) for x in va}
    te_p = {canonical_person_id(x) for x in te}
    assert tr_p.isdisjoint(va_p)
    assert tr_p.isdisjoint(te_p)
    assert va_p.isdisjoint(te_p)


def test_assign_bucket_respects_tolerance() -> None:
    assert assign_bucket(-19.0) == -20.0
    assert assign_bucket(1.2) == 0.0
    assert assign_bucket(28.5) == 30.0
    assert assign_bucket(40.0) is None
