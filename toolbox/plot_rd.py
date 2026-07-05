"""Publication-quality Rate-Distortion curve generation and BD-Rate computation."""
import matplotlib.pyplot as plt
import numpy as np
from rich.console import Console

console = Console()

def plot_rd_comparison(results_a, results_b, label_a, label_b, metric="avg_psnr_db", ylabel="PSNR (dB)"):
    fig, ax = plt.subplots(figsize=(9, 5))
    style = {"hyperprior": ("#1f77b4", "o"), "jpeg": ("#ff7f0e", "^"), "webp": ("#2ca02c", "s")}

    for results, suffix, ls in [(results_a, label_a, "-"), (results_b, label_b, "--")]:
        if results is None:
            continue
        for codec in ("hyperprior", "jpeg", "webp"):
            entries = sorted(results[codec], key=lambda e: e["avg_bpp"])
            color, marker = style[codec]
            ax.plot([e["avg_bpp"] for e in entries], [e[metric] for e in entries], color=color, marker=marker, linestyle=ls, label=f"{codec}-{suffix}", linewidth=1.5)

    ax.set_xlabel("Bitrate (bpp)")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Rate-Distortion: {ylabel} — Kodak vs CLIC")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    plt.tight_layout()
    plt.show()


def bd_rate(ref_bpp: np.ndarray, ref_metric: np.ndarray, target_bpp: np.ndarray, target_metric: np.ndarray) -> float:
    """Bjontegaard Delta-Rate (BD-Rate).

    Measures the average bitrate saving of *target* vs *reference* for the
    same quality level, expressed as a percentage.

    Negative BD-Rate ⟹ target achieves the same quality at a lower bitrate
    (target is better). Positive ⟹ target needs more bits (worse).

    Args:
        ref_bpp: Reference codec bitrates (bpp), 1-D array.
        ref_metric: Reference codec quality values, 1-D array.
        target_bpp: Target codec bitrates (bpp), 1-D array.
        target_metric: Target codec quality values, 1-D array.

    Returns:
        BD-Rate in percent. Returns ``float('nan')`` if the metric ranges
        do not overlap sufficiently (< 2 points each).
    """
    # Fit degree-3 polynomials: log(bpp) = f(metric)
    try:
        log_ref_bpp = np.log(ref_bpp)
        log_tgt_bpp = np.log(target_bpp)

        min_metric = max(ref_metric.min(), target_metric.min())
        max_metric = min(ref_metric.max(), target_metric.max())

        if max_metric <= min_metric:
            console.print("[orange]Warning: BD-Rate: no overlapping metric range.[/orange]")
            return float("nan")

        ref_poly = np.polyfit(ref_metric, log_ref_bpp, deg=3)
        tgt_poly = np.polyfit(target_metric, log_tgt_bpp, deg=3)

        ref_int = np.polyval(np.polyint(ref_poly), [min_metric, max_metric])
        tgt_int = np.polyval(np.polyint(tgt_poly), [min_metric, max_metric])

        ref_area = (ref_int[1] - ref_int[0]) / (max_metric - min_metric)
        tgt_area = (tgt_int[1] - tgt_int[0]) / (max_metric - min_metric)

        bd = (np.exp(tgt_area - ref_area) - 1.0) * 100.0
        return float(bd)
    except (np.linalg.LinAlgError, ValueError) as exc:
        console.print(f"[orange]BD-Rate computation failed: {exc}[/orange]")
        return float("nan")

def compute_bdrate_table(results, dataset_name):
    hp = results["hyperprior"]
    jpeg = results["jpeg"]
    hp_bpp = np.array([e["avg_bpp"] for e in hp])
    hp_psnr = np.array([e["avg_psnr_db"] for e in hp])
    j_bpp = np.array([e["avg_bpp"] for e in jpeg])
    j_psnr = np.array([e["avg_psnr_db"] for e in jpeg])
    bd = bd_rate(j_bpp, j_psnr, hp_bpp, hp_psnr)
    return {"dataset": dataset_name, "BD-Rate vs JPEG (PSNR)": f"{bd:+.1f}%"}