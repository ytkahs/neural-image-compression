"""CompressAI wrapper for the Ballé et al. (2018) hyperprior model."""
import torch
import torch.nn as nn
from compressai.zoo import bmshj2018_hyperprior
from rich.console import Console

console = Console()

QUALITY_TO_LAMBDA: dict[int, float] = {
    1: 0.0016,
    2: 0.0032,
    3: 0.0075,
    4: 0.0150,
    5: 0.0300,
    6: 0.0450,
}


class HyperpriorModel:
    """bmshj2018_hyperprior model (quality 1–6, Vimeo-90k pre-trained weights)."""

    def __init__(self, quality: int, pretrained: bool = True, device: str = "cuda") -> None:
        if quality not in QUALITY_TO_LAMBDA:
            raise ValueError(f"quality must be 1–6, got {quality}")

        self.quality = quality
        self.lmbda = QUALITY_TO_LAMBDA[quality]

        if device == "cuda" and not torch.cuda.is_available():
            console.print(f"[grenn]CUDA unavailable — using CPU.[/green]")
            device = "cpu"
        self.device = torch.device(device)

        self.model: nn.Module = bmshj2018_hyperprior(quality=quality, pretrained=pretrained).to(self.device)
        self.model.eval()
        self._updated = False

    def update(self) -> None:
        """Update CDF tables — required before compress/decompress."""
        self.model.update(force=True)
        self._updated = True

    def compress(self, image: torch.Tensor) -> dict:
        """Compress an image [1, 3, H, W] → dict with strings, shape, bpp."""
        if not self._updated:
            raise RuntimeError("Call model.update() first.")

        image = image.to(self.device, dtype=torch.float32)
        _, _, h, w = image.shape

        with torch.no_grad():
            out = self.model.compress(image)

        total_bytes = sum(len(s) for strings in out["strings"] for s in strings)
        return {
            "strings": out["strings"],
            "shape": out["shape"],
            "bpp": float(total_bytes * 8 / (h * w)),
        }

    def decompress(self, compressed: dict, height: int, width: int) -> torch.Tensor:
        """Rebuild the image from the compressed bitstream."""
        if not self._updated:
            raise RuntimeError("Call model.update() first.")

        with torch.no_grad():
            out = self.model.decompress(compressed["strings"], compressed["shape"])
        return out["x_hat"].clamp(0.0, 1.0)

    def forward(self, image: torch.Tensor) -> dict:
        return self.model(image)

    def aux_loss(self) -> torch.Tensor:
        return self.model.aux_loss()

    def parameters(self):
        return self.model.parameters()

    def aux_parameters(self):
        return self.model.aux_parameters()

    def state_dict(self) -> dict:
        return self.model.state_dict()

    def load_state_dict(self, state_dict: dict) -> None:
        self.model.load_state_dict(state_dict)
