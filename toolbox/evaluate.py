"""Main evaluation pipeline: hyperprior model + JPEG/WebP baselines on Kodak."""
from tqdm import tqdm

from toolbox.metrics import compute_all_metrics
from toolbox.baselines import encode_decode_jpeg, encode_decode_webp
from toolbox.model import QUALITY_TO_LAMBDA, HyperpriorModel

def evaluate_hyperprior(dataset, qualities, device):
    """Run hyperprior model on all images for each quality level."""
    results = []
    for q in qualities:
        model = HyperpriorModel(quality=q, pretrained=True, device=device)
        model.update()
        bpps, psnrs, mssims = [], [], []

        for item in tqdm(dataset, desc=f"Hyperprior q={q}"):
            image = item["image"].unsqueeze(0)
            compressed = model.compress(image)
            recon = model.decompress(compressed, item["height"], item["width"])
            m = compute_all_metrics(image, recon, compressed["bpp"])
            bpps.append(m.bpp)
            psnrs.append(m.psnr_db)
            mssims.append(m.ms_ssim_db)

        n = len(bpps)
        results.append({"quality": q, "lambda": QUALITY_TO_LAMBDA[q], "avg_bpp": sum(bpps) / n, "avg_psnr_db": sum(psnrs) / n, "avg_ms_ssim_db": sum(mssims) / n})
    return results

def evaluate_baselines(dataset, jpeg_q, webp_q):
    """Average JPEG and WebP results over all images."""
    jpeg_acc = {q: [] for q in jpeg_q}
    webp_acc = {q: [] for q in webp_q}

    for item in tqdm(dataset, desc="Baselines"):
        image = item["image"].unsqueeze(0)
        for q in jpeg_q:
            recon, bpp = encode_decode_jpeg(image, q)
            jpeg_acc[q].append(compute_all_metrics(image, recon, bpp))
        for q in webp_q:
            recon, bpp = encode_decode_webp(image, q)
            webp_acc[q].append(compute_all_metrics(image, recon, bpp))

    def avg(acc, q):
        ms = acc[q]
        n = len(ms)
        return {
            "quality": q,
            "avg_bpp": sum(m.bpp for m in ms) / n,
            "avg_psnr_db": sum(m.psnr_db for m in ms) / n,
            "avg_ms_ssim_db": sum(m.ms_ssim_db for m in ms) / n,
        }

    jpeg_res = sorted([avg(jpeg_acc, q) for q in jpeg_q], key=lambda x: x["avg_bpp"])
    webp_res = sorted([avg(webp_acc, q) for q in webp_q], key=lambda x: x["avg_bpp"])
    return jpeg_res, webp_res


def run_full_eval(dataset, name, device, jpeg_qualities, webp_qualities, qualities):
    """Run all codecs on one dataset and return a results dict."""  
    hp = evaluate_hyperprior(dataset, qualities, device)
    jpeg, webp = evaluate_baselines(dataset, jpeg_qualities, webp_qualities)
    return {"hyperprior": hp, "jpeg": jpeg, "webp": webp, "dataset": name}