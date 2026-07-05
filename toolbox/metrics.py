"""PSNR, MS-SSIM and VMAF metrics."""
import json
import math
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from rich.console import Console
import torch
from pytorch_msssim import ms_ssim

console = Console()

class ImageMetrics:
    def __init__(self, psnr_db: float, ms_ssim_db: float, vmaf: float, bpp: float):
        self.psnr_db = psnr_db
        self.ms_ssim_db = ms_ssim_db
        self.vmaf = vmaf
        self.bpp = bpp


def compute_psnr(original: torch.Tensor, reconstructed: torch.Tensor, data_range: float = 1.0) -> float:
    mse = torch.mean((original.float() - reconstructed.float()) ** 2).item()
    if mse == 0.0:
        return math.inf
    return 10.0 * math.log10(data_range**2 / mse)


def compute_ms_ssim_db(original: torch.Tensor, reconstructed: torch.Tensor) -> float:
    val = ms_ssim(original.float(), reconstructed.float(), data_range=1.0, size_average=True).item()
    one_minus = 1.0 - val
    if one_minus <= 0.0:
        return math.inf
    return -10.0 * math.log10(one_minus)

def is_vmaf_available() -> bool:
    if shutil.which("ffmpeg") is None:
        return False
    try:
        result = subprocess.run(["ffmpeg", "-filters"], capture_output=True, text=True, timeout=10)
        return "libvmaf" in result.stdout or "libvmaf" in result.stderr
    except (subprocess.TimeoutExpired, OSError):
        return False


def compute_vmaf(original_path: Path, distorted_path: Path, log_dir: Path = Path(tempfile.gettempdir())) -> float:
    if not is_vmaf_available():
        console.print("[orange]Warning: ffmpeg/libvmaf not found — VMAF = -1.0[/orange]")
        return -1.0

    log_path = log_dir / f"vmaf_{uuid.uuid4().hex}.json"
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", str(original_path), "-i", str(distorted_path),
        "-lavfi", f"libvmaf=log_path={log_path}:log_fmt=json",
        "-f", "null", "-",
    ]
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=120)
        with open(log_path) as fh:
            return float(json.load(fh)["pooled_metrics"]["vmaf"]["mean"])
    except Exception as exc:  # noqa: BLE001
        console.print(f"[orange]VMAF failed: {exc}[/orange]")
        return -1.0
    finally:
        log_path.unlink(missing_ok=True)


def compute_all_metrics(original: torch.Tensor, reconstructed: torch.Tensor, bpp: float, original_path: Path | None = None, reconstructed_path: Path | None = None, tmp_dir: Path = Path(tempfile.gettempdir())) -> ImageMetrics:
    vmaf = -1.0
    if original_path and reconstructed_path:
        vmaf = compute_vmaf(original_path, reconstructed_path, log_dir=tmp_dir)
    return ImageMetrics(psnr_db=compute_psnr(original, reconstructed), ms_ssim_db=compute_ms_ssim_db(original, reconstructed), vmaf=vmaf, bpp=bpp)
