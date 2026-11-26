"""CPU smoke test for the BreaKHis pipeline.

Generates a tiny set of synthetic images named like BreaKHis files, builds a
patient-level split, trains one epoch of a small EfficientNet with random
weights, and runs Grad-CAM. It checks the pipeline end to end on a machine
with no GPU and no dataset; it says nothing about accuracy.

Usage:
    python src/smoke_test.py
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from breakhis import (  # noqa: E402
    SUBTYPES,
    Config,
    GradCAM,
    build_patient_level_split,
    denormalise,
    patient_id,
    predict_image,
    train,
)

CLASS_CODES = {
    "ADENOSIS": ("B", "A"),
    "FIBROADENOMA": ("B", "F"),
    "PHYLLODES_TUMOR": ("B", "PT"),
    "TUBULAR_ADENOMA": ("B", "TA"),
    "DUCTAL_CARCINOMA": ("M", "DC"),
    "LOBULAR_CARCINOMA": ("M", "LC"),
    "MUCINOUS_CARCINOMA": ("M", "MC"),
    "PAPILLARY_CARCINOMA": ("M", "PC"),
}


def make_fake_dataset(root: str, patients_per_class: int = 4,
                      mags=(40, 100), per_mag: int = 2, size: int = 64) -> None:
    rng = np.random.default_rng(0)
    for folder, label in SUBTYPES.items():
        tumour, code = CLASS_CODES[label]
        for p in range(patients_per_class):
            pid = f"{p + 10}-{1000 + p}XX"
            for mag in mags:
                directory = os.path.join(root, tumour, folder, f"SOB_{pid}",
                                         str(mag))
                os.makedirs(directory, exist_ok=True)
                for seq in range(per_mag):
                    name = (f"SOB_{tumour}_{code}-{pid}-{mag}-"
                            f"{seq + 1:03d}.png")
                    arr = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
                    Image.fromarray(arr).save(os.path.join(directory, name))


def main() -> int:
    tmp = tempfile.mkdtemp(prefix="breakhis_smoke_")
    source = os.path.join(tmp, "raw")
    target = os.path.join(tmp, "split")
    try:
        make_fake_dataset(source)

        sample = "SOB_B_A-14-22549AB-100-001.png"
        assert patient_id(sample) == "14-22549AB", patient_id(sample)
        print(f"patient_id({sample}) -> 14-22549AB")

        summary = build_patient_level_split(source, target, seed=0)
        assert len(summary) == 8

        # Verify no patient appears in more than one split.
        seen: dict[str, str] = {}
        for split in ("train", "val", "test"):
            for label in SUBTYPES.values():
                folder = os.path.join(target, split, label)
                for name in os.listdir(folder):
                    pid = f"{label}/{patient_id(name)}"
                    if pid in seen:
                        assert seen[pid] == split, (
                            f"patient {pid} is in both {seen[pid]} and {split}"
                        )
                    seen[pid] = split
        print(f"no patient leaks across splits ({len(seen)} patients)")

        cfg = Config(
            data_root=target, img_size=64, batch_size=4, epochs=1,
            num_workers=0, patience=1, arch="efficientnet_b0",
            pretrained=False, device="cpu",
            checkpoint=os.path.join(tmp, "smoke.pth"),
        )
        out = train(cfg)
        print(f"test metrics: {out['test_metrics']}")

        test_set, classes = out["sets"]["test"], out["classes"]
        path = test_set.samples[0][0]
        label = predict_image(path, out["test_model"], classes,
                              out["test_tf"], out["device"])
        print(f"predict_image -> {label}")

        # Grad-CAM must run on the trainable model, not the EMA copy.
        model = out["model"]
        model.load_state_dict(
            __import__("torch").load(cfg.checkpoint, map_location="cpu")
        )
        cam_helper = GradCAM(model, model.features[-1])
        img_tensor, _ = test_set[0]
        cam, idx = cam_helper(img_tensor.unsqueeze(0))
        cam_helper.remove()
        assert cam.ndim == 2 and np.isfinite(cam).all()
        assert denormalise(img_tensor).shape == img_tensor.shape
        print(f"Grad-CAM map {cam.shape} for class {classes[idx]}")

        print("\nsmoke test passed")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
