"""Differentiable frame warping with bilinear sampling."""
import torch
import torch.nn.functional as F


def warp_frame(frame: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Warp a frame forward by an optical flow field.

    For each pixel (x, y) in the output, we sample the input at
    position (x + dx, y + dy) using bilinear interpolation.

    Args:
        frame: (B, C, H, W) input frame, values in [0, 1].
        flow:  (B, 2, H, W) flow in pixels. flow[:, 0] = dx, flow[:, 1] = dy.

    Returns:
        Warped frame (B, C, H, W), same shape as input.
    """
    B, _, H, W = frame.shape

    # Build a regular pixel grid, shape (1, H, W, 2), values in pixels.
    ys = torch.arange(H, device=frame.device, dtype=torch.float32)
    xs = torch.arange(W, device=frame.device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")  # (H, W) each
    grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)  # (1, H, W, 2)

    # Add flow displacement.
    flow_hw = flow.permute(0, 2, 3, 1)  # (B, H, W, 2), dx first
    new_grid = grid + flow_hw

    # Normalise to [-1, 1] for grid_sample.
    new_grid[..., 0] = 2.0 * new_grid[..., 0] / max(W - 1, 1) - 1.0
    new_grid[..., 1] = 2.0 * new_grid[..., 1] / max(H - 1, 1) - 1.0

    warped = F.grid_sample(
        frame,
        new_grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return warped


def pad_to_multiple(tensor: torch.Tensor, multiple: int = 64) -> tuple[torch.Tensor, tuple[int, int]]:
    """Pad H and W to the next multiple of *multiple* (CompressAI needs 64)."""
    _, _, H, W = tensor.shape
    pad_h = (-H) % multiple
    pad_w = (-W) % multiple
    padded = F.pad(tensor, [0, pad_w, 0, pad_h], mode="reflect")
    return padded, (H, W)


def unpad(tensor: torch.Tensor, original_hw: tuple[int, int]) -> torch.Tensor:
    """Crop a padded tensor back to the original spatial size."""
    H, W = original_hw
    return tensor[:, :, :H, :W]

