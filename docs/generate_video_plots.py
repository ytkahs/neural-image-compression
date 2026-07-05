"""Generate video comparison plots for docs/ from saved or live results."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DOCS = Path(__file__).resolve().parent


def plot_from_data(data: dict) -> None:
    frames = data["frames"]
    idx = [f["idx"] for f in frames]
    types = [f["type"] for f in frames]

    video_psnr = [f["psnr_db"] for f in frames]
    mjpeg_psnr = [f["mjpeg_psnr_db"] for f in frames]
    bpp_res = [f["bpp_res"] for f in frames]
    bpp_flow = [f["bpp_flow"] for f in frames]
    mjpeg_bpp = [f["mjpeg_bpp"] for f in frames]

    # ── PSNR per frame ────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(idx, mjpeg_psnr, "o--", color="#ff7f0e", label="MJPEG (intra only)", linewidth=1.5)
    ax.plot(idx, video_psnr, "o-", color="#1f77b4", label="Video codec (I+P)", linewidth=2)
    for i, ft in zip(idx, types):
        if ft == "I":
            ax.axvline(i, color="gray", linestyle=":", alpha=0.6)
    ax.set_xlabel("Frame index")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Per-frame PSNR — Video codec vs MJPEG  (dotted lines = I-frames)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(DOCS / "video_psnr.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ── Bitrate per frame ───────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(idx, bpp_res, label="Residual bpp", color="#1f77b4", alpha=0.8)
    ax.bar(idx, bpp_flow, bottom=bpp_res, label="Flow bpp", color="#aec7e8", alpha=0.9)
    ax.plot(idx, mjpeg_bpp, "o--", color="#ff7f0e", label="MJPEG bpp", linewidth=1.5)
    for i, ft in zip(idx, types):
        if ft == "I":
            ax.axvline(i, color="gray", linestyle=":", alpha=0.6)
    ax.set_xlabel("Frame index")
    ax.set_ylabel("Bits per pixel (bpp)")
    ax.set_title("Per-frame bitrate  (dotted lines = I-frames)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(DOCS / "video_bpp.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("Saved docs/video_psnr.png and docs/video_bpp.png")


def enrich_with_mjpeg(data: dict) -> dict:
    """Run MJPEG baseline to fill per-frame mjpeg_bpp and mjpeg_psnr_db."""
    import sys
    import torch
    from tqdm import tqdm

    root = DOCS.parent
    sys.path.insert(0, str(root))

    from toolbox.metrics import compute_psnr
    from toolbox.model import HyperpriorModel
    from toolbox.video.video_dataset import SyntheticVideoDataset
    from toolbox.video.warp import pad_to_multiple, unpad

    meta = data["metadata"]
    quality = meta["quality"]
    device = "cpu"

    dataset = SyntheticVideoDataset(
        image_path=root / "data" / "kodak" / meta["base_image"],
        num_frames=meta["num_frames"],
        dx_per_frame=3.0,
        dy_per_frame=1.0,
        resize=(256, 384),
    )
    frames = list(dataset)

    codec = HyperpriorModel(quality=quality, pretrained=True, device=device)
    codec.update()

    mjpeg = []
    for frame in tqdm(frames, desc="MJPEG"):
        frame = frame.to(device)
        padded, hw = pad_to_multiple(frame, 64)
        comp = codec.compress(padded)
        recon = unpad(codec.decompress(comp, padded.shape[2], padded.shape[3]), hw)
        mjpeg.append({"bpp": comp["bpp"], "psnr_db": compute_psnr(frame, recon)})

    for i, f in enumerate(data["frames"]):
        f["mjpeg_bpp"] = round(mjpeg[i]["bpp"], 3)
        f["mjpeg_psnr_db"] = round(mjpeg[i]["psnr_db"], 2)

    data["summary"]["mjpeg"]["avg_bpp"] = round(float(np.mean([m["bpp"] for m in mjpeg])), 3)
    data["summary"]["mjpeg"]["avg_psnr_db"] = round(float(np.mean([m["psnr_db"] for m in mjpeg])), 2)
    return data


if __name__ == "__main__":
    json_path = DOCS / "video_results.json"
    data = json.load(open(json_path, encoding="utf-8"))
    data = enrich_with_mjpeg(data)
    json.dump(data, open(json_path, "w", encoding="utf-8"), indent=2)
    plot_from_data(data)
