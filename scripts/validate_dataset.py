#!/usr/bin/env python3
"""
Dataset Validation & Split Manifest Generator CLI
Audits BUSI, Kvasir-SEG, CVC-ClinicDB, ISIC 2017, or ISIC 2018 datasets,
checks image/mask correspondence and binary mask integrity, and optionally
writes a deterministic 70/30 split manifest.
"""

import argparse
import json
import sys
from pathlib import Path
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from datasets import (
    BUSIDataset,
    KvasirSEGDataset,
    ClinicDBDataset,
    ISICDataset,
    PairedSegmentationTransform,
    audit_samples,
    deterministic_split,
    discover_busi_samples,
    discover_clinicdb_samples,
    discover_isic_samples,
    discover_kvasir_samples,
    save_manifest,
)


def main():
    parser = argparse.ArgumentParser(description="Validate medical segmentation dataset and generate 70/30 split.")
    parser.add_argument("--dataset", type=str, required=True, choices=["busi", "kvasir", "clinicdb", "isic2017", "isic2018"])
    parser.add_argument("--root", type=str, required=True, help="Dataset root directory")
    parser.add_argument("--include-normal", action="store_true", help="BUSI only: include normal scans")
    parser.add_argument("--patient-csv", type=str, default=None, help="Optional CSV mapping filename -> patient_id")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.30)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--manifest-out", type=str, default=None, help="Optional output path for split manifest JSON")
    args = parser.parse_args()

    if args.dataset == "busi":
        samples = discover_busi_samples(args.root, include_normal=args.include_normal, patient_metadata_csv=args.patient_csv)
        ds_cls = BUSIDataset
    elif args.dataset == "kvasir":
        samples = discover_kvasir_samples(args.root)
        ds_cls = KvasirSEGDataset
    elif args.dataset == "clinicdb":
        samples = discover_clinicdb_samples(args.root)
        ds_cls = ClinicDBDataset
    else:
        samples = discover_isic_samples(args.root, version=args.dataset)
        ds_cls = ISICDataset

    audit = audit_samples(samples, dataset_name=args.dataset)
    print(json.dumps(audit, indent=2))
    if not audit["is_clean"]:
        print("[FAIL] Dataset audit found missing masks or corrupt files.", file=sys.stderr)
        sys.exit(1)

    manifest = deterministic_split(samples, val_ratio=args.val_ratio, seed=args.seed, dataset_name=args.dataset)
    print(f"Split level: {manifest['split_level']} | Train: {manifest['train_count']} | Val: {manifest['val_count']}")

    if args.manifest_out:
        out_path = save_manifest(manifest, args.manifest_out)
        print(f"Saved manifest to {out_path}")

    # Validate loading & binary values on all samples
    tf = PairedSegmentationTransform(img_size=args.img_size, is_train=False, return_tensors=False)
    ds = ds_cls(samples, transform=tf)
    for i in range(len(ds)):
        item = ds[i]
        img, msk = item["image"], item["mask"]
        assert tuple(img.shape) == (3, args.img_size, args.img_size), f"Bad image shape: {img.shape}"
        assert tuple(msk.shape) == (1, args.img_size, args.img_size), f"Bad mask shape: {msk.shape}"
        uniq = np.unique(msk)
        assert set(uniq.tolist()).issubset({0.0, 1.0}), f"Non-binary mask values: {uniq}"

    print(f"[PASS] Validated {len(ds)} samples successfully.")


if __name__ == "__main__":
    main()
