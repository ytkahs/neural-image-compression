"""Optical flow estimation using RAFT-Small (torchvision)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _to_uint8(frame: torch.Tensor) -> torch.Tensor:
    """Convert a float [0, 1] tensor to uint8 [0, 255]."""
    return (frame.clamp(0.0, 1.0) * 255).byte()


class RAFTFlow:
    """Wrapper around torchvision RAFT-Small for dense optical flow.

    RAFT (Recurrent All-Pairs Field Transforms) estimates the per-pixel
    displacement between two frames. We use the small variant which is
    faster and needs less memory.

    Reference: Teed & Deng, ECCV 2020.
    """

    def __init__(self, device: str = "cpu") -> None:
        from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

        weights = Raft_Small_Weights.DEFAULT
        self._transforms = weights.transforms()
        self._model = raft_small(weights=weights).to(device).eval()
        self.device = device

    @torch.no_grad()
    def estimate(self, frame1: torch.Tensor, frame2: torch.Tensor) -> torch.Tensor:
        """Estimate optical flow from frame1 to frame2.

        Args:
            frame1: (1, 3, H, W) float tensor in [0, 1].
            frame2: (1, 3, H, W) float tensor in [0, 1].

        Returns:
            flow: (1, 2, H, W) tensor — flow[0, 0] = dx, flow[0, 1] = dy,
                  values in pixels.
        """
        f1_u8 = _to_uint8(frame1)
        f2_u8 = _to_uint8(frame2)

        # RAFT requires H and W to be divisible by 8.
        f1_p, (H, W) = _pad8(f1_u8)
        f2_p, _ = _pad8(f2_u8)

        f1_t, f2_t = self._transforms(f1_p, f2_p)
        flow_list = self._model(
            f1_t.to(self.device),
            f2_t.to(self.device),
        )
        # flow_list is coarse → fine; take the finest prediction.
        flow = flow_list[-1]
        return flow[:, :, :H, :W]


def _pad8(tensor: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    """Pad H and W to the next multiple of 8 for RAFT compatibility."""
    _, _, H, W = tensor.shape
    pad_h = (-H) % 8
    pad_w = (-W) % 8
    padded = F.pad(tensor.float(), [0, pad_w, 0, pad_h])
    return padded, (H, W)


def compress_flow_jpeg(flow: torch.Tensor, quality: int = 50) -> tuple[bytes, bytes]:
    """Encode each flow channel as a JPEG grayscale image.

    This is a simple proxy for flow compression.  In a learned codec you
    would compress the flow with a second hyperprior network.

    Args:
        flow: (1, 2, H, W) flow tensor in pixels.
        quality: JPEG quality (0–100).

    Returns:
        Tuple of two JPEG byte strings (channel 0, channel 1).
    """
    import io

    from PIL import Image

    _, _, H, W = flow.shape
    results = []
    for c in range(2):
        channel = flow[0, c].cpu().numpy()
        # Normalise to [0, 255] assuming flow in [-64, 64] pixels.
        scaled = ((channel + 64) / 128 * 255).clip(0, 255).astype("uint8")
        img = Image.fromarray(scaled, mode="L")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        results.append(buf.getvalue())
    return results[0], results[1]


def decompress_flow_jpeg(
    bytes0: bytes,
    bytes1: bytes,
    height: int,
    width: int,
) -> torch.Tensor:
    """Reconstruct a flow tensor from two JPEG-compressed channels.

    Args:
        bytes0: JPEG bytes for channel 0 (dx).
        bytes1: JPEG bytes for channel 1 (dy).
        height: Original frame height.
        width: Original frame width.

    Returns:
        Reconstructed flow tensor (1, 2, H, W) in pixels.
    """
    import io

    import numpy as np
    from PIL import Image

    channels = []
    for b in (bytes0, bytes1):
        img = Image.open(io.BytesIO(b)).convert("L")
        arr = np.asarray(img, dtype=np.float32)
        # Invert the normalisation.
        channel = arr / 255 * 128 - 64
        channels.append(torch.from_numpy(channel))
    flow = torch.stack(channels, dim=0).unsqueeze(0)  # (1, 2, H, W)
    return flow
