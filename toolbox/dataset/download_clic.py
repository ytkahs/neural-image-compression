"""Download and extract the CLIC 2021 Professional training split."""
import sys
import shutil
import zipfile
from pathlib import Path
import requests
from rich.console import Console
from tqdm import tqdm

console = Console()

CLIC_URL = "https://data.vision.ee.ethz.ch/cvl/clic/professional_train_2020.zip"
DEFAULT_DEST = Path("data/clic/train")


def download_clic(dest_dir: Path = DEFAULT_DEST) -> None:
    """Download and extract the CLIC 2021 Professional training set.

    Args:
        dest_dir: Directory to extract images into.

    Raises:
        RuntimeError: If the download fails.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir.parent / "train_professional.zip"

    if not zip_path.exists():
        console.print(f"  Fetching [cyan]{CLIC_URL}[/cyan] ...")
        response = requests.get(CLIC_URL, stream=True, timeout=120)
        if response.status_code != 200:
            raise RuntimeError(f"Failed to download CLIC dataset — HTTP {response.status_code}")

        total = int(response.headers.get("content-length", 0))
        with (open(zip_path, "wb") as fh, tqdm(total=total, unit="B", unit_scale=True, desc="train_professional.zip") as bar):
            for chunk in response.iter_content(chunk_size=65536):
                fh.write(chunk)
                bar.update(len(chunk))
    else:
        console.print(f"[dim]Archive already present at {zip_path}[/dim]")

    console.print(f"Extracting to [cyan]{dest_dir}[/cyan] ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        for member in tqdm(members, desc="Extracting", unit="file"):
            zf.extract(member, dest_dir)

    for item in dest_dir.iterdir():
        if item.is_dir() and item.name != "train":
            shutil.rmtree(item)

    num_images = len(list(dest_dir.rglob("*.png"))) + len(list(dest_dir.rglob("*.jpg")))


    console.print(f"\n[bold green] CLIC 2021 ready: {num_images} images at {dest_dir.resolve()}[/bold green]")


if __name__ == "__main__":
    download_clic()
