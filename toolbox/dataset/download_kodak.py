"""Download all 24 Kodak lossless true-colour images to data/kodak/."""
import sys
from pathlib import Path
import requests
from rich.console import Console
from tqdm import tqdm

console = Console()

KODAK_BASE_URL = "http://r0k.us/graphics/kodak/kodak/kodim{:02d}.png"
NUM_IMAGES = 24
DEFAULT_DEST = Path("data/kodak")


def download_file(url: str, dest: Path) -> None:
    """Download a single file with a per-file tqdm progress bar.

    Args:
        url: Full URL to fetch.
        dest: Destination file path.

    Raises:
        RuntimeError: If the HTTP response is not 200.
    """
    response = requests.get(url, stream=True, timeout=60)
    if response.status_code != 200:
        raise RuntimeError(f"Failed to download {url} — HTTP {response.status_code}")

    total = int(response.headers.get("content-length", 0))
    with (open(dest, "wb") as fh, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name, leave=False) as bar):
        for chunk in response.iter_content(chunk_size=8192):
            fh.write(chunk)
            bar.update(len(chunk))


def download_kodak(dest_dir: Path = DEFAULT_DEST) -> None:
    """Download all 24 Kodak images.

    Args:
        dest_dir: Directory to save the images.

    Raises:
        RuntimeError: If any image fails to download.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    failed: list[str] = []

    for idx in range(1, NUM_IMAGES + 1):
        url = KODAK_BASE_URL.format(idx)
        dest = dest_dir / f"kodim{idx:02d}.png"

        if dest.exists():
            console.print(f"[dim]Skipping {dest.name} (already exists)[/dim]")
            continue

        console.print(f"Downloading [cyan]{dest.name}[/cyan] ...")
        try:
            download_file(url, dest)
        except RuntimeError as exc:
            console.print(str(exc))
            failed.append(dest.name)

    if failed:
        raise RuntimeError(f"The following images failed to download: {', '.join(failed)}")


if __name__ == "__main__":
    download_kodak()
