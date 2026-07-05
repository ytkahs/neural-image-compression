"""Datasets for video compression experiments."""
from pathlib import Path
from typing import Iterator

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image


class SyntheticVideoDataset:
    """Generate a synthetic video from a single still image.

    Each frame is the base image shifted by a small amount.  This simulates
    a camera pan and creates realistic inter-frame correlation, without
    needing an external video file.

    Args:
        image_path:   Path to a PNG/JPEG base image.
        num_frames:   Number of frames to generate.
        dx_per_frame: Horizontal shift in pixels per frame (can be float).
        dy_per_frame: Vertical shift in pixels per frame.
        resize:       Optional (H, W) to resize the base image first.
    """

    def __init__(self, image_path: str | Path, num_frames: int = 16, dx_per_frame: float = 2.0, dy_per_frame: float = 0.0, resize: tuple[int, int] | None = (256, 384)) -> None:
        self.num_frames = num_frames
        self.dx_per_frame = dx_per_frame
        self.dy_per_frame = dy_per_frame

        img = Image.open(image_path).convert("RGB")
        if resize is not None:
            img = img.resize((resize[1], resize[0]), Image.LANCZOS)

        # Keep the base image as a float tensor (1, 3, H, W).
        self._base: torch.Tensor = TF.to_tensor(img).unsqueeze(0)

    def __len__(self) -> int:
        return self.num_frames

    def __iter__(self) -> Iterator[torch.Tensor]:
        for i in range(self.num_frames):
            yield self[i]

    def __getitem__(self, idx: int) -> torch.Tensor:
        """Return frame *idx* as a (1, 3, H, W) float tensor in [0, 1]."""
        dx = self.dx_per_frame * idx
        dy = self.dy_per_frame * idx

        # Use affine grid to apply sub-pixel translation.
        _, _, H, W = self._base.shape
        theta = torch.tensor([[1.0, 0.0, -2.0 * dx / W], [0.0, 1.0, -2.0 * dy / H]], dtype=torch.float32).unsqueeze(0)  # (1, 2, 3)

        grid = F.affine_grid(theta, self._base.shape, align_corners=True)
        shifted = F.grid_sample(self._base, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return shifted


class FolderVideoDataset:
    """Load video frames stored as individual image files in a folder.

    Files are sorted alphabetically (frame_000.png, frame_001.png, …).

    Args:
        folder:   Directory containing image files.
        glob:     File pattern (default: ``*.png``).
        resize:   Optional (H, W) to resize all frames.
        max_frames: Limit the number of frames to load.
    """

    def __init__(self, folder: str | Path, glob: str = "*.png", resize: tuple[int, int] | None = None, max_frames: int | None = None) -> None:
        folder = Path(folder)
        paths = sorted(folder.glob(glob))
        if max_frames is not None:
            paths = paths[:max_frames]
        self._paths = paths
        self._resize = resize

    def __len__(self) -> int:
        return len(self._paths)

    def __iter__(self) -> Iterator[torch.Tensor]:
        for i in range(len(self)):
            yield self[i]

    def __getitem__(self, idx: int) -> torch.Tensor:
        """Return frame *idx* as a (1, 3, H, W) float tensor in [0, 1]."""
        img = Image.open(self._paths[idx]).convert("RGB")
        if self._resize is not None:
            img = img.resize((self._resize[1], self._resize[0]), Image.LANCZOS)
        return TF.to_tensor(img).unsqueeze(0)
