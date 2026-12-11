#!/usr/bin/env python3
"""
Phase 3: Dataset Integrity, Splitting, Augmentation, and Loader Test Suite
Exercises real file I/O using temporary synthetic datasets matching the exact
directory layouts of BUSI, Kvasir-SEG, CVC-ClinicDB, ISIC 2017, and ISIC 2018.
"""

import csv
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from datasets import (
    BUSIDataset,
    ClinicDBDataset,
    ISICDataset,
    KvasirSEGDataset,
    PairedSegmentationTransform,
    audit_samples,
    deterministic_split,
    discover_busi_samples,
    discover_clinicdb_samples,
    discover_isic_samples,
    discover_kvasir_samples,
    load_manifest,
    save_manifest,
    verify_manifest_no_leakage,
)


def _write_rgb_image(path: Path, size=(64, 64), color=(120, 80, 200)):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=color)
    img.save(path)


def _write_mask_image(path: Path, size=(64, 64), box=(10, 10, 30, 30)):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((size[1], size[0]), dtype=np.uint8)
    x0, y0, x1, y1 = box
    arr[y0:y1, x0:x1] = 255
    Image.fromarray(arr, mode="L").save(path)


class TestPhase3Datasets(unittest.TestCase):
    def test_busi_loader_multimask_normal_exclusion_and_patient_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "BUSI"
            # 4 benign, 4 malignant, 2 normal; benign (1) has 2 lesion masks
            for i in range(1, 5):
                _write_rgb_image(root / "benign" / f"benign ({i}).png", color=(10 * i, 50, 50))
                _write_mask_image(root / "benign" / f"benign ({i})_mask.png", box=(5, 5, 20, 20))
            _write_mask_image(root / "benign" / "benign (1)_mask_1.png", box=(30, 30, 50, 50))

            for i in range(1, 5):
                _write_rgb_image(root / "malignant" / f"malignant ({i}).png", color=(20 * i, 10, 10))
                _write_mask_image(root / "malignant" / f"malignant ({i})_mask.png", box=(15, 15, 45, 45))

            for i in range(1, 3):
                _write_rgb_image(root / "normal" / f"normal ({i}).png", color=(5 * i, 5, 5))
                _write_mask_image(root / "normal" / f"normal ({i})_mask.png", box=(0, 0, 0, 0))

            # Default include_normal=False -> 8 samples
            samples = discover_busi_samples(str(root), include_normal=False)
            self.assertEqual(len(samples), 8)
            self.assertTrue(all(s["patient_id"] is None for s in samples))

            # Check multi-mask merge on benign (1)
            b1 = [s for s in samples if s["image_path"].endswith("benign (1).png")][0]
            self.assertEqual(len(b1["mask_paths"]), 2)
            ds = BUSIDataset([b1], transform=PairedSegmentationTransform(img_size=256, is_train=False, return_tensors=False))
            item = ds[0]
            self.assertEqual(item["image"].shape, (3, 256, 256))
            self.assertEqual(item["mask"].shape, (1, 256, 256))
            self.assertEqual(set(np.unique(item["mask"]).tolist()), {0.0, 1.0})
            # Both boxes merged -> foreground area larger than single box
            self.assertGreater(item["mask"].sum(), (15 * 15) * 16)

            # include_normal=True -> 10 samples
            all_samples = discover_busi_samples(str(root), include_normal=True)
            self.assertEqual(len(all_samples), 10)

            # Patient-level splitting via metadata CSV prevents leakage
            csv_path = Path(tmp) / "patients.csv"
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["filename", "patient_id"])
                for i in range(1, 5):
                    writer.writerow([f"benign ({i}).png", f"P{(i - 1) // 2}"])
                    writer.writerow([f"malignant ({i}).png", f"P{2 + (i - 1) // 2}"])

            p_samples = discover_busi_samples(str(root), include_normal=False, patient_metadata_csv=str(csv_path))
            manifest = deterministic_split(p_samples, val_ratio=0.30, seed=42, dataset_name="busi")
            self.assertEqual(manifest["split_level"], "patient")
            verify_manifest_no_leakage(manifest)

            # Reproducibility + save/load manifest
            manifest_path = Path(tmp) / "manifest.json"
            save_manifest(manifest, str(manifest_path))
            loaded = load_manifest(str(manifest_path))
            self.assertEqual(loaded["train"], manifest["train"])
            self.assertEqual(loaded["val"], manifest["val"])

    def test_kvasir_and_clinicdb_loaders(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Kvasir-SEG layout
            k_root = Path(tmp) / "Kvasir-SEG"
            for i in range(6):
                _write_rgb_image(k_root / "images" / f"poly_{i}.jpg", color=(i * 30, 20, 40))
                _write_mask_image(k_root / "masks" / f"poly_{i}.jpg", box=(10, 10, 40, 40))
            k_samples = discover_kvasir_samples(str(k_root))
            self.assertEqual(len(k_samples), 6)
            self.assertTrue(audit_samples(k_samples, "kvasir")["is_clean"])
            k_ds = KvasirSEGDataset(k_samples, transform=PairedSegmentationTransform(img_size=256, is_train=False, return_tensors=False))
            self.assertEqual(k_ds[0]["image"].shape, (3, 256, 256))
            self.assertEqual(k_ds[0]["mask"].shape, (1, 256, 256))

            # CVC-ClinicDB layout
            c_root = Path(tmp) / "CVC-ClinicDB"
            for i in range(5):
                _write_rgb_image(c_root / "Original" / f"{i + 1}.png", color=(20, i * 40, 60))
                _write_mask_image(c_root / "Ground Truth" / f"{i + 1}.png", box=(12, 12, 48, 48))
            c_samples = discover_clinicdb_samples(str(c_root))
            self.assertEqual(len(c_samples), 5)
            self.assertTrue(audit_samples(c_samples, "clinicdb")["is_clean"])
            c_ds = ClinicDBDataset(c_samples, transform=PairedSegmentationTransform(img_size=256, is_train=False, return_tensors=False))
            self.assertEqual(c_ds[0]["mask"].shape, (1, 256, 256))

    def test_isic_2017_and_2018_loaders(self):
        with tempfile.TemporaryDirectory() as tmp:
            i17 = Path(tmp) / "ISIC2017"
            for i in range(4):
                _write_rgb_image(i17 / "ISIC-2017_Training_Data" / f"ISIC_000000{i}.jpg", color=(i * 40, 30, 30))
                _write_mask_image(i17 / "ISIC-2017_Training_Part1_GroundTruth" / f"ISIC_000000{i}_segmentation.png")
            s17 = discover_isic_samples(str(i17), version="isic2017")
            self.assertEqual(len(s17), 4)
            self.assertTrue(audit_samples(s17, "isic2017")["is_clean"])
            ds17 = ISICDataset(s17, transform=PairedSegmentationTransform(img_size=256, is_train=False, return_tensors=False))
            self.assertEqual(ds17[0]["image"].shape, (3, 256, 256))

            i18 = Path(tmp) / "ISIC2018"
            for i in range(4):
                _write_rgb_image(i18 / "ISIC2018_Task1-2_Training_Input" / f"ISIC_000010{i}.jpg", color=(30, i * 40, 30))
                _write_mask_image(i18 / "ISIC2018_Task1_Training_GroundTruth" / f"ISIC_000010{i}_segmentation.png")
            s18 = discover_isic_samples(str(i18), version="isic2018")
            self.assertEqual(len(s18), 4)
            self.assertTrue(audit_samples(s18, "isic2018")["is_clean"])

    def test_audit_detects_missing_mask_and_corrupt_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Kvasir-SEG"
            _write_rgb_image(root / "images" / "good.png", color=(10, 20, 30))
            _write_mask_image(root / "masks" / "good.png")
            _write_rgb_image(root / "images" / "nomask.png", color=(40, 50, 60))
            (root / "images" / "corrupt.png").write_bytes(b"not-a-valid-png")
            _write_mask_image(root / "masks" / "corrupt.png")

            samples = discover_kvasir_samples(str(root))
            report = audit_samples(samples, "kvasir")
            self.assertFalse(report["is_clean"])
            self.assertEqual(report["missing_masks_count"], 1)
            self.assertEqual(report["corrupt_images_count"], 1)

    def test_paired_augmentation_preserves_alignment_and_binary_mask(self):
        # Asymmetric square in top-left quadrant of 64x64 image & mask
        img_arr = np.zeros((64, 64, 3), dtype=np.uint8)
        msk_arr = np.zeros((64, 64), dtype=np.uint8)
        img_arr[4:20, 4:20, :] = 255
        msk_arr[4:20, 4:20] = 255
        img = Image.fromarray(img_arr, mode="RGB")
        msk = Image.fromarray(msk_arr, mode="L")

        tf_train = PairedSegmentationTransform(
            img_size=256,
            is_train=True,
            hflip_prob=1.0,
            vflip_prob=0.0,
            rotate_prob=0.0,
            mean=(0.0, 0.0, 0.0),
            std=(1.0, 1.0, 1.0),
            seed=123,
            return_tensors=False,
        )
        img_out, msk_out = tf_train(img, msk)
        self.assertEqual(img_out.shape, (3, 256, 256))
        self.assertEqual(msk_out.shape, (1, 256, 256))
        self.assertEqual(set(np.unique(msk_out).tolist()), {0.0, 1.0})
        # After horizontal flip, foreground in both image and mask must be on the right half (x > 128)
        self.assertEqual(msk_out[0, :, :128].sum(), 0.0)
        self.assertGreater(msk_out[0, :, 128:].sum(), 0.0)
        self.assertEqual(img_out[0, :, :128].sum(), 0.0)
        self.assertGreater(img_out[0, :, 128:].sum(), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
