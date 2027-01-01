"""Validate and safely extract the official CUHK Avenue archives."""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

from config import PROJECT_ROOT
from training.avenue_data import (
    audit_avenue_dataset,
    inspect_mat_archive,
    prepare_avenue_archives,
    save_audit_report,
)

OFFICIAL_DATASET_URL = (
    "https://www.cse.cuhk.edu.hk/~leojia/projects/detectabnormal/Avenue_Dataset.zip"
)
OFFICIAL_LABELS_URL = (
    "https://www.cse.cuhk.edu.hk/~leojia/projects/detectabnormal/ground_truth_demo.zip"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-archive",
        default=r"F:\cuhk_avenue\official_recovery\Avenue_Dataset.zip",
    )
    parser.add_argument(
        "--ground-truth-archive",
        default=r"F:\cuhk_avenue\official_recovery\ground_truth_demo.zip",
    )
    parser.add_argument("--decode-all", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    dataset_archive = Path(args.dataset_archive)
    ground_truth_archive = Path(args.ground_truth_archive)
    dataset_root = PROJECT_ROOT / "data" / "raw" / "avenue"
    ground_truth_root = PROJECT_ROOT / "data" / "annotations" / "avenue_ground_truth"
    dataset_root, ground_truth_root = prepare_avenue_archives(
        dataset_archive,
        ground_truth_archive,
        dataset_root,
        ground_truth_root,
    )
    audit = audit_avenue_dataset(
        dataset_root,
        ground_truth_root,
        decode_all=args.decode_all,
    )
    audit["official_source"] = {
        "dataset_page": "https://www.cse.cuhk.edu.hk/~leojia/projects/detectabnormal/dataset.html",
        "dataset_archive_url": OFFICIAL_DATASET_URL,
        "ground_truth_archive_url": OFFICIAL_LABELS_URL,
        "dataset_archive_bytes": dataset_archive.stat().st_size,
        "dataset_archive_sha256": sha256(dataset_archive),
        "ground_truth_archive_bytes": ground_truth_archive.stat().st_size,
        "ground_truth_archive_sha256": sha256(ground_truth_archive),
    }
    mat_metadata = inspect_mat_archive(dataset_archive)
    report_dir = PROJECT_ROOT / "outputs" / "reports"
    save_audit_report(
        audit,
        mat_metadata,
        report_dir / "avenue_dataset_audit.json",
        report_dir / "avenue_dataset_audit.md",
    )
    print(
        f"Validated {audit['training_video_count']} training videos, "
        f"{audit['testing_video_count']} test videos, and "
        f"{audit['ground_truth_video_count']} mask sequences."
    )
    print(f"Audit: {report_dir / 'avenue_dataset_audit.md'}")


if __name__ == "__main__":
    main()
