"""JPEG and WebP baselines."""
from __future__ import annotations

import io
import tempfile
import uuid
from pathlib import Path

import torch
import torchvision.transforms.functional as TF
from PIL import Image

from toolbox.metrics import ImageMetrics, compute_all_metrics


def encode_decode_jpeg(image: torch.Tensor, quality: int, subsampling: int = 0) -> tuple[torch.Tensor, float]:
    _, _, h, w = image.shape
    pil = TF.to_pil_image(image.squeeze(0).clamp(0, 1))
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=quality, subsampling=subsampling)
    size = buf.tell()
    buf.seek(0)
    recon = TF.to_tensor(Image.open(buf).convert("RGB")).unsqueeze(0)
    return recon, float(size * 8 / (h * w))


def encode_decode_webp(image: torch.Tensor, quality: int) -> tuple[torch.Tensor, float]:
    _, _, h, w = image.shape
    pil = TF.to_pil_image(image.squeeze(0).clamp(0, 1))
    buf = io.BytesIO()
    pil.save(buf, format="WEBP", quality=quality, lossless=False)
    size = buf.tell()
    buf.seek(0)
    recon = TF.to_tensor(Image.open(buf).convert("RGB")).unsqueeze(0)
    return recon, float(size * 8 / (h * w))


def _sweep(
    image: torch.Tensor,
    qualities: list[int],
    encode_fn,
    codec: str,
    original_path: Path | None = None,
    tmp_dir: Path = Path(tempfile.gettempdir()),
) -> list[ImageMetrics]:
    results: list[ImageMetrics] = []
    for q in qualities:
        recon, bpp = encode_fn(image, q)
        recon_path = None
        if original_path:
            recon_path = tmp_dir / f"{codec}_q{q}_{uuid.uuid4().hex}.png"
            TF.to_pil_image(recon.squeeze(0)).save(str(recon_path))
        results.append(compute_all_metrics(image, recon, bpp, original_path, recon_path, tmp_dir))
        if recon_path and recon_path.exists():
            recon_path.unlink(missing_ok=True)
    results.sort(key=lambda m: m.bpp)
    return results


def sweep_jpeg(
    image: torch.Tensor,
    qualities: list[int],
    original_path: Path | None = None,
    tmp_dir: Path = Path(tempfile.gettempdir()),
) -> list[ImageMetrics]:
    return _sweep(image, qualities, encode_decode_jpeg, "jpeg", original_path, tmp_dir)


def sweep_webp(
    image: torch.Tensor,
    qualities: list[int],
    original_path: Path | None = None,
    tmp_dir: Path = Path(tempfile.gettempdir()),
) -> list[ImageMetrics]:
    return _sweep(image, qualities, encode_decode_webp, "webp", original_path, tmp_dir)
