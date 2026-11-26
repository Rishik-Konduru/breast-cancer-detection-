"""BreaKHis 8-class histopathology classification with EfficientNet-B5.

The notebook (B5_net.ipynb) calls into this module so that the same code can
be exercised by src/smoke_test.py without a GPU.

Dataset: https://www.kaggle.com/datasets/ambarish/breakhis
"""

from __future__ import annotations

import copy
import os
import random
import re
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm.auto import tqdm

SUBTYPES = {
    "adenosis": "ADENOSIS",
    "fibroadenoma": "FIBROADENOMA",
    "phyllodes_tumor": "PHYLLODES_TUMOR",
    "tubular_adenoma": "TUBULAR_ADENOMA",
    "ductal_carcinoma": "DUCTAL_CARCINOMA",
    "lobular_carcinoma": "LOBULAR_CARCINOMA",
    "mucinous_carcinoma": "MUCINOUS_CARCINOMA",
    "papillary_carcinoma": "PAPILLARY_CARCINOMA",
}

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")

IMNET_MEAN = [0.485, 0.456, 0.406]
IMNET_STD = [0.229, 0.224, 0.225]

# BreaKHis file names look like SOB_B_A-14-22549AB-100-001.png, where
# "14-22549AB" identifies the patient (slide) and 100 is the magnification.
_PATIENT_RE = re.compile(r"^[A-Z]+_[BM]_[A-Z]+-(.+?)-\d+-\d+\.", re.IGNORECASE)


@dataclass
class Config:
    """Training configuration. The notebook overrides these as needed."""

    data_root: str = "/content/BreakHis_8class_patient_split"
    img_size: int = 456
    batch_size: int = 24
    epochs: int = 20
    base_lr: float = 8e-4
    patience: int = 5
    num_workers: int = 2
    seed: int = 42
    use_ema: bool = True
    mixup_alpha: float = 0.15
    label_smooth: float = 0.03
    max_grad_norm: float = 3.0
    arch: str = "efficientnet_b5"
    pretrained: bool = True
    checkpoint: str = "best_breakhis_effb5.pth"
    device: str | None = field(default=None)

    def resolved_device(self) -> torch.device:
        if self.device is not None:
            return torch.device(self.device)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def patient_id(path: str) -> str:
    """Return the patient/slide identifier encoded in a BreaKHis file name.

    Splitting on images alone leaks data: the same slide is photographed at
    40x, 100x, 200x and 400x, so near-identical images would land in both the
    train and test split and inflate the scores. Grouping by this identifier
    keeps every image of a patient on one side of the split.
    """
    name = os.path.basename(path)
    match = _PATIENT_RE.match(name)
    if match:
        return match.group(1)
    # Unrecognised naming: fall back to the file name so that the image is at
    # least treated as its own group rather than silently grouped with others.
    return os.path.splitext(name)[0]


def collect_images(source: str) -> dict[str, list[str]]:
    """Map each class label to the image paths found under `source`."""
    found: dict[str, list[str]] = {label: [] for label in SUBTYPES.values()}
    for root, _dirs, files in os.walk(source):
        root_lower = root.lower()
        for key, label in SUBTYPES.items():
            if key in root_lower:
                found[label].extend(
                    os.path.join(root, f) for f in files
                    if f.lower().endswith(IMAGE_EXTS)
                )
                break
    return found


def build_patient_level_split(
    source: str,
    target: str,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
    link: bool = True,
) -> dict[str, dict[str, int]]:
    """Create train/val/test folders of links, split by patient within class.

    Returns per-class image counts. `target` must not already exist, so that a
    stale split can never be silently reused.
    """
    if os.path.exists(target):
        raise FileExistsError(
            f"{target} already exists - remove it first if you want to rebuild"
        )

    rng = random.Random(seed)
    splits = ("train", "val", "test")
    for split in splits:
        for label in SUBTYPES.values():
            os.makedirs(os.path.join(target, split, label), exist_ok=True)

    summary: dict[str, dict[str, int]] = {}
    for label, paths in collect_images(source).items():
        by_patient: dict[str, list[str]] = {}
        for path in paths:
            by_patient.setdefault(patient_id(path), []).append(path)

        patients = sorted(by_patient)
        rng.shuffle(patients)
        n = len(patients)
        n_train = int(ratios[0] * n)
        n_val = int(ratios[1] * n)
        if n >= 3:  # never leave val or test empty when the class allows it
            n_train = max(n_train, 1)
            n_val = max(n_val, 1)
            n_train = min(n_train, n - 2)
            n_val = min(n_val, n - n_train - 1)
        groups = {
            "train": patients[:n_train],
            "val": patients[n_train:n_train + n_val],
            "test": patients[n_train + n_val:],
        }

        counts = {}
        for split, split_patients in groups.items():
            written = 0
            for pid in split_patients:
                for path in by_patient[pid]:
                    dest = os.path.join(
                        target, split, label, os.path.basename(path)
                    )
                    if os.path.exists(dest):
                        continue
                    if link:
                        os.symlink(os.path.abspath(path), dest)
                    else:
                        import shutil
                        shutil.copy2(path, dest)
                    written += 1
            counts[split] = written
            counts[f"{split}_patients"] = len(split_patients)
        summary[label] = counts
        print(f"{label}: train={counts['train']} val={counts['val']} "
              f"test={counts['test']} "
              f"(patients {counts['train_patients']}/"
              f"{counts['val_patients']}/{counts['test_patients']})")

    return summary


def build_transforms(img_size: int):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(0.25, 0.25, 0.25),
        transforms.ToTensor(),
        transforms.Normalize(IMNET_MEAN, IMNET_STD),
    ])
    test_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMNET_MEAN, IMNET_STD),
    ])
    return train_tf, test_tf


def build_loaders(cfg: Config):
    train_tf, test_tf = build_transforms(cfg.img_size)
    sets = {
        "train": datasets.ImageFolder(f"{cfg.data_root}/train", train_tf),
        "val": datasets.ImageFolder(f"{cfg.data_root}/val", test_tf),
        "test": datasets.ImageFolder(f"{cfg.data_root}/test", test_tf),
    }
    pin = torch.cuda.is_available()
    generator = torch.Generator().manual_seed(cfg.seed)
    loaders = {
        name: DataLoader(
            ds,
            batch_size=cfg.batch_size,
            shuffle=(name == "train"),
            num_workers=cfg.num_workers,
            pin_memory=pin,
            persistent_workers=cfg.num_workers > 0,
            **({"generator": generator} if name == "train" else {}),
        )
        for name, ds in sets.items()
    }
    return sets, loaders, test_tf


def class_weights(train_set, num_classes: int, device) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.int64)
    for _, label in train_set.samples:
        counts[label] += 1
    w = 1.0 / np.maximum(counts, 1)
    w = w / w.sum() * num_classes
    return torch.tensor(w, dtype=torch.float32, device=device)


def build_model(cfg: Config, num_classes: int) -> nn.Module:
    factory = getattr(models, cfg.arch)
    model = factory(weights="IMAGENET1K_V1" if cfg.pretrained else None)

    # Fine-tune the classifier plus the last feature block only.
    for p in model.parameters():
        p.requires_grad = False
    for p in model.features[-1].parameters():
        p.requires_grad = True

    in_feats = model.classifier[-1].in_features
    model.classifier = nn.Sequential(
        nn.Linear(in_feats, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(0.35),
        nn.Linear(512, num_classes),
    )
    return model


class EMA:
    """Exponential moving average of the model weights, used for evaluation."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for ema_p, p in zip(self.model.parameters(), model.parameters()):
            ema_p.data.mul_(self.decay).add_(p.data, alpha=1 - self.decay)
        for ema_b, b in zip(self.model.buffers(), model.buffers()):
            ema_b.data.copy_(b.data)


def _mixup(x, y, alpha):
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], (y, y[idx]), lam


@torch.no_grad()
def evaluate(loader, model, criterion, device, use_cuda: bool):
    model.eval()
    total, correct, n = 0.0, 0, 0
    y_true: list[int] = []
    y_pred: list[int] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if use_cuda:
            x = x.to(memory_format=torch.channels_last)
        with autocast("cuda", enabled=use_cuda):
            out = model(x)
            loss = criterion(out, y)
        total += loss.item()
        pred = out.argmax(1)
        correct += (pred == y).sum().item()
        n += y.size(0)
        y_true.extend(y.cpu().tolist())
        y_pred.extend(pred.cpu().tolist())
    return (
        total / max(len(loader), 1),
        correct / max(n, 1),
        f1_score(y_true, y_pred, average="macro", zero_division=0),
        y_true,
        y_pred,
    )


def train(cfg: Config):
    """Train the model and return (model_used_for_eval, raw_model, history)."""
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = cfg.resolved_device()
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    sets, loaders, test_tf = build_loaders(cfg)
    classes = sets["train"].classes
    num_classes = len(classes)

    model = build_model(cfg, num_classes).to(device)
    if use_cuda:
        model = model.to(memory_format=torch.channels_last)

    ema = EMA(model) if cfg.use_ema else None
    criterion = nn.CrossEntropyLoss(
        weight=class_weights(sets["train"], num_classes, device),
        label_smoothing=cfg.label_smooth,
    )
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(params, lr=cfg.base_lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=4)
    scaler = GradScaler(enabled=use_cuda)

    best_f1, waited, history = -1.0, 0, []
    for epoch in range(cfg.epochs):
        model.train()
        running = 0.0
        pbar = tqdm(loaders["train"], desc=f"Epoch {epoch + 1}/{cfg.epochs}")
        for step, (x, y) in enumerate(pbar):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if use_cuda:
                x = x.to(memory_format=torch.channels_last)

            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=use_cuda):
                if cfg.mixup_alpha > 0 and x.size(0) > 1:
                    xm, (y1, y2), lam = _mixup(x, y, cfg.mixup_alpha)
                    out = model(xm)
                    loss = lam * criterion(out, y1) + \
                        (1 - lam) * criterion(out, y2)
                else:
                    out = model(x)
                    loss = criterion(out, y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()

            if ema is not None:
                ema.update(model)
            scheduler.step(epoch + step / max(len(loaders["train"]), 1))
            running += loss.item()
            pbar.set_postfix(loss=loss.item())

        train_loss = running / max(len(loaders["train"]), 1)
        eval_model = ema.model if ema is not None else model
        val_loss, val_acc, val_f1, _, _ = evaluate(
            loaders["val"], eval_model, criterion, device, use_cuda
        )
        history.append({"epoch": epoch + 1, "train_loss": train_loss,
                        "val_loss": val_loss, "val_acc": val_acc,
                        "val_f1": val_f1})
        print(f"Train {train_loss:.4f} | Val {val_loss:.4f} | "
              f"Acc {val_acc:.4f} | F1 {val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1, waited = val_f1, 0
            torch.save(eval_model.state_dict(), cfg.checkpoint)
            print("saved best model")
        else:
            waited += 1
            if waited >= cfg.patience:
                print("early stopping")
                break

    ckpt = torch.load(cfg.checkpoint, map_location=device)
    if ema is not None:
        ema.model.load_state_dict(ckpt)
        test_model = ema.model
    else:
        model.load_state_dict(ckpt)
        test_model = model

    test_loss, test_acc, test_f1, y_true, y_pred = evaluate(
        loaders["test"], test_model, criterion, device, use_cuda
    )
    print(f"\nTest | Loss {test_loss:.4f} | Acc {test_acc:.4f} | "
          f"F1 {test_f1:.4f}")
    print(classification_report(y_true, y_pred, labels=range(num_classes),
                                target_names=classes, digits=4,
                                zero_division=0))

    return {
        "test_model": test_model,
        "model": model,
        "classes": classes,
        "history": history,
        "test_metrics": {"loss": test_loss, "acc": test_acc, "f1": test_f1},
        "confusion_matrix": confusion_matrix(y_true, y_pred,
                                             labels=range(num_classes)),
        "sets": sets,
        "test_tf": test_tf,
        "device": device,
    }


def predict_image(path: str, model, classes, test_tf, device) -> str:
    """Predict one image with flip test-time augmentation."""
    from PIL import Image

    tta = [
        test_tf,
        transforms.Compose(
            [transforms.RandomHorizontalFlip(p=1.0), *test_tf.transforms]
        ),
        transforms.Compose(
            [transforms.RandomVerticalFlip(p=1.0), *test_tf.transforms]
        ),
    ]
    img = Image.open(path).convert("RGB")
    model.eval()
    probs = 0
    with torch.no_grad():
        for tfm in tta:
            x = tfm(img).unsqueeze(0).to(device)
            probs = probs + torch.softmax(model(x), dim=1)
    probs = probs / len(tta)
    return classes[int(probs.argmax(1).item())]


class GradCAM:
    """Grad-CAM for a torchvision classifier.

    Note: this needs gradients, so it cannot run on the EMA copy whose
    parameters all have requires_grad=False - pass the trained model and load
    the best checkpoint into it instead.
    """

    def __init__(self, model: nn.Module, layer: nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        self._handles = [
            layer.register_forward_hook(self._save_activation),
            layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module, _inp, out):
        self.activations = out

    def _save_gradient(self, _module, _grad_in, grad_out):
        self.gradients = grad_out[0]

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None):
        was_training = self.model.training
        self.model.eval()
        # Re-enable gradients: the fine-tuning step freezes most parameters,
        # and the backward pass needs them to reach the target layer.
        requires_grad = {}
        for name, p in self.model.named_parameters():
            requires_grad[name] = p.requires_grad
            p.requires_grad_(True)
        try:
            self.model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                out = self.model(x)
                if class_idx is None:
                    class_idx = int(out.argmax(1).item())
                out[0, class_idx].backward()
            weights = self.gradients[0].mean(dim=(1, 2), keepdim=True)
            cam = (weights * self.activations[0]).sum(0).clamp(min=0)
            cam = cam / (cam.max() + 1e-8)
            return cam.detach().cpu().numpy(), class_idx
        finally:
            for name, p in self.model.named_parameters():
                p.requires_grad_(requires_grad[name])
            if was_training:
                self.model.train()


def denormalise(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMNET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMNET_STD).view(3, 1, 1)
    return (x.cpu() * std + mean).clamp(0, 1)
