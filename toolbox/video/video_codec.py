"""Motion-compensated video codec: I-frames + P-frames with optical flow."""
from dataclasses import dataclass, field
from typing import List

import torch

from toolbox.metrics import compute_psnr, compute_ms_ssim_db
from toolbox.model import HyperpriorModel
from toolbox.video.optical_flow import (
    RAFTFlow,
    compress_flow_jpeg,
    decompress_flow_jpeg,
)
from toolbox.video.warp import pad_to_multiple, unpad, warp_frame


@dataclass
class FrameResult:
    """Metrics and data for one decoded frame."""

    frame_idx: int
    frame_type: str          # "I" or "P"
    bpp_residual: float      # bits per pixel for the image/residual codec
    bpp_flow: float          # bits per pixel for the compressed flow
    bpp_total: float         # bpp_residual + bpp_flow
    psnr_db: float
    ms_ssim_db: float
    recon: torch.Tensor      # (1, 3, H, W) reconstructed frame


@dataclass
class VideoResult:
    """Aggregated results for a full video sequence."""

    frames: List[FrameResult] = field(default_factory=list)

    @property
    def avg_bpp(self) -> float:
        return sum(f.bpp_total for f in self.frames) / len(self.frames)

    @property
    def avg_psnr_db(self) -> float:
        return sum(f.psnr_db for f in self.frames) / len(self.frames)

    @property
    def avg_ms_ssim_db(self) -> float:
        return sum(f.ms_ssim_db for f in self.frames) / len(self.frames)

    @property
    def i_frames(self) -> List[FrameResult]:
        return [f for f in self.frames if f.frame_type == "I"]

    @property
    def p_frames(self) -> List[FrameResult]:
        return [f for f in self.frames if f.frame_type == "P"]


class VideoCodec:
    """Learned video codec with motion compensation.

    Architecture
    ------------
    Each GOP (group of pictures) starts with an **I-frame** compressed
    directly by the HyperpriorModel.  Subsequent **P-frames** use:

        1. Optical flow estimation  (RAFT-Small)
        2. Motion-compensated prediction  (bilinear warp)
        3. Residual compression  (HyperpriorModel)
        4. Flow compression  (per-channel JPEG proxy)

    The reconstructed P-frame is:

        frame_hat = warp(prev_recon, flow_hat) + residual_hat

    Bitrate breakdown
    -----------------
    - I-frame bpp:  bits used by the hyperprior codec.
    - P-frame bpp:  residual bpp + flow bpp (JPEG proxy).

    Note: In a production learned video codec (e.g., DVC, DCVC), the
    optical flow is also compressed with a learned entropy model.  Here
    we use JPEG as a simple proxy so the flow bitrate is realistic but
    not optimal.

    Args:
        quality:        Hyperprior quality level (1-6).
        device:         "cpu" or "cuda".
        gop_size:       Number of frames per GOP (I-frame period).
        flow_quality:   JPEG quality for flow compression (1-100).
    """

    def __init__(self, quality: int = 3, device: str = "cpu", gop_size: int = 8, flow_quality: int = 50) -> None:
        self.quality = quality
        self.device = device
        self.gop_size = gop_size
        self.flow_quality = flow_quality

        self._image_codec = HyperpriorModel(quality=quality, pretrained=True, device=device)
        self._image_codec.update()

        self._flow_estimator = RAFTFlow(device=device)


    def encode_decode(self, frames: list[torch.Tensor]) -> VideoResult:
        """Encode and immediately decode a list of frames.

        Args:
            frames: List of (1, 3, H, W) float tensors in [0, 1].
                    All frames must have the same spatial size.

        Returns:
            VideoResult with per-frame metrics.
        """
        result = VideoResult()
        prev_recon: torch.Tensor | None = None

        for idx, frame in enumerate(frames):
            is_iframe = (idx % self.gop_size == 0)

            if is_iframe:
                fr = self.encode_decode_iframe(frame, idx)
            else:
                assert prev_recon is not None
                fr = self.encode_decode_pframe(frame, prev_recon, idx)

            result.frames.append(fr)
            prev_recon = fr.recon.detach()

        return result

    def encode_decode_iframe(self, frame: torch.Tensor, idx: int) -> FrameResult:
        """Compress one I-frame with the image hyperprior."""
        frame = frame.to(self.device)
        padded, original_hw = pad_to_multiple(frame, multiple=64)

        compressed = self._image_codec.compress(padded)
        recon_padded = self._image_codec.decompress(compressed, padded.shape[2], padded.shape[3])
        recon = unpad(recon_padded, original_hw)

        bpp = compressed["bpp"]
        return FrameResult(
            frame_idx=idx,
            frame_type="I",
            bpp_residual=bpp,
            bpp_flow=0.0,
            bpp_total=bpp,
            psnr_db=compute_psnr(frame, recon),
            ms_ssim_db=compute_ms_ssim_db(frame, recon),
            recon=recon,
        )

    def encode_decode_pframe(self, frame: torch.Tensor, prev_recon: torch.Tensor, idx: int) -> FrameResult:
        """Compress one P-frame using motion compensation + residual.

        Steps
        -----
        1. Estimate flow between previous reconstruction and current frame.
        2. JPEG-compress the flow and decompress it (simulate quantisation).
        3. Warp previous reconstruction with the quantised flow → prediction.
        4. Compute residual = frame − prediction.
        5. Shift residual to [0, 1] and compress with hyperprior.
        6. Reconstruct: frame_hat = prediction + (residual_hat − 0.5) * 2.
        """
        frame = frame.to(self.device)
        prev_recon = prev_recon.to(self.device)
        _, _, H, W = frame.shape

        flow = self._flow_estimator.estimate(prev_recon, frame)  # (1,2,H,W)
        b0, b1 = compress_flow_jpeg(flow, quality=self.flow_quality)
        flow_hat = decompress_flow_jpeg(b0, b1, H, W).to(self.device)
        flow_bpp = (len(b0) + len(b1)) * 8 / (H * W)

        pred = warp_frame(prev_recon, flow_hat)

        residual = frame - pred # range ≈ [-1, 1]
        res_shifted = (residual * 0.5 + 0.5).clamp(0, 1)

        padded_res, original_hw = pad_to_multiple(res_shifted, multiple=64)

        compressed_res = self._image_codec.compress(padded_res)
        recon_res_padded = self._image_codec.decompress(compressed_res, padded_res.shape[2], padded_res.shape[3])
        recon_res_shifted = unpad(recon_res_padded, original_hw)

        recon_res = (recon_res_shifted - 0.5) * 2.0    # back to [-1, 1]
        recon = (pred + recon_res).clamp(0.0, 1.0)

        residual_bpp = compressed_res["bpp"]

        return FrameResult(
            frame_idx=idx,
            frame_type="P",
            bpp_residual=residual_bpp,
            bpp_flow=flow_bpp,
            bpp_total=residual_bpp + flow_bpp,
            psnr_db=compute_psnr(frame, recon),
            ms_ssim_db=compute_ms_ssim_db(frame, recon),
            recon=recon,
        )
