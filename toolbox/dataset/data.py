"""Kodak (evaluation) and CLIC (optional training) datasets."""
from pathlib import Path
from typing import Any, Callable
import random
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import torchvision.transforms.functional as TF

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"}

class KodakDataset(Dataset):
    """24 Kodak images for evaluation (768x512 or 512x768)."""

    NUM_IMAGES = 24

    def __init__(self, root: str | Path, transform: Callable | None = None) -> None:
        self.root = Path(root)
        self.transform = transform or transforms.Compose([transforms.ToTensor()])
        self.paths = sorted(p for p in self.root.iterdir() if p.suffix in _IMAGE_EXT)

        if not self.paths:
            raise FileNotFoundError(
                f"No images in {self.root}. Run: python download_kodak.py"
            )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        path = self.paths[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
            w, h = img.size
            tensor = self.transform(img)
        return {
            "image": tensor,
            "filepath": str(path.resolve()),
            "height": h,
            "width": w,
            "filename": path.stem,
        }


class CLICEvalDataset(Dataset):
    """Small CLIC subset for evaluation (fixed size 768x512)."""

    TARGET_W, TARGET_H = 768, 512

    def __init__(self, root: Path, num_images: int = 24, seed: int = 42):
        all_paths = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        rng = random.Random(seed)
        if len(all_paths) > num_images:
            self.paths = sorted(rng.sample(all_paths, num_images))
        else:
            self.paths = all_paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        img = Image.open(path).convert("RGB")
        img = img.resize((self.TARGET_W, self.TARGET_H), Image.BICUBIC)
        tensor = TF.to_tensor(img)
        return {
            "image": tensor,
            "filepath": str(path.resolve()),
            "height": self.TARGET_H,
            "width": self.TARGET_W,
            "filename": path.stem,
        }
