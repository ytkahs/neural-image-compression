# Neural Image Compression — Scale Hyperprior (Ballé et al., 2018)

A personal project that evaluates the **scale hyperprior** neural codec on standard image datasets and compares it with **JPEG** and **WebP**.

- Paper: [Variational image compression with a scale hyperprior](https://arxiv.org/abs/1802.01436)
- Library: [CompressAI](https://github.com/InterDigitalInc/CompressAI)

The main workflow is in **`main.ipynb`**. All reusable code lives in **`toolbox/`**.

---

## What this project does

1. Download the **Kodak** test set (24 images) and a **CLIC 2021** subset.
2. Compress images with the pretrained **Hyperprior** model (6 quality levels).
3. Run **JPEG** and **WebP** baselines on the same images.
4. Measure **PSNR**, **MS-SSIM**, and bitrate (**bpp**).
5. Plot rate-distortion curves and compute **BD-Rate** vs JPEG.
6. Extend to **video** with optical flow and motion-compensated P-frames (`video_compression.ipynb`).

---

## Results

Evaluation was run on **CPU** with pretrained CompressAI weights (`bmshj2018_hyperprior`).

### Kodak (24 images)

| Quality | λ      | bpp   | PSNR (dB) | MS-SSIM (dB) |
|:-------:|:------:|:-----:|:---------:|:------------:|
| 1       | 0.0016 | 0.131 | 27.58     | 11.01        |
| 2       | 0.0032 | 0.209 | 29.20     | 12.55        |
| 3       | 0.0075 | 0.320 | 30.97     | 14.27        |
| 4       | 0.0150 | 0.478 | 32.84     | 16.18        |
| 5       | 0.0300 | 0.669 | 34.53     | 18.01        |
| 6       | 0.0450 | 0.939 | 36.74     | 19.87        |

### BD-Rate vs JPEG (PSNR)

A **negative** BD-Rate means the neural model uses **fewer bits** for the same quality.

| Dataset | BD-Rate vs JPEG | BD-Rate vs WebP |
|---------|:---------------:|:---------------:|
| Kodak   | **−59.1%**      | −28.8%          |
| CLIC (24 images, 768×512) | **−63.4%** | −39.5% |

### Rate-distortion curves

![PSNR rate-distortion curve](docs/rd_psnr.png)

![MS-SSIM rate-distortion curve](docs/rd_msssim.png)

### Analysis

**Kodak.** The Hyperprior model clearly beats classical codecs on this benchmark. At **quality 3** (medium bitrate), it reaches **0.32 bpp**, **30.97 dB PSNR**, and **14.27 dB MS-SSIM**. At **quality 6** (high bitrate), PSNR rises to **36.74 dB** for **0.94 bpp**. Compared to JPEG, the model saves about **60% of the bitrate** at the same PSNR (BD-Rate **−59.1%**). WebP is closer to the neural model, but Hyperprior is still better (**−28.8%**).

**CLIC subset.** We tested 24 CLIC images resized to **768×512** for a fair comparison with Kodak. Results are slightly better than on Kodak: **−63.4% BD-Rate vs JPEG**. At quality 3, CLIC reaches **0.29 bpp** and **31.61 dB PSNR** — better than Kodak at a **lower** bitrate. CLIC photos are often smoother and more natural, so they compress more efficiently than the mixed Kodak scenes.

**VMAF.** Perceptual VMAF scores need `ffmpeg` with `libvmaf`. On Windows this was not available, so VMAF is skipped in the notebook, even though it is implemented.

---

## Project structure

```
Neural Image Compression/
├── main.ipynb                  # Image pipeline (download → evaluate → plots)
├── video_compression.ipynb     # Video extension (motion compensation)
├── config.yaml                 # Paths, quality levels, output folders
├── requirements.txt
├── docs/
│   ├── rd_psnr.png             # Image RD curve (PSNR)
│   ├── rd_msssim.png           # Image RD curve (MS-SSIM)
│   ├── video_psnr.png          # Video per-frame PSNR
│   ├── video_bpp.png           # Video per-frame bitrate
│   ├── video_results.json      # Video demo metrics
│   └── generate_video_plots.py # Script to regenerate video figures
├── toolbox/
│   ├── model.py                # Hyperprior wrapper (CompressAI)
│   ├── metrics.py              # PSNR, MS-SSIM, VMAF
│   ├── baselines.py            # JPEG and WebP encode/decode
│   ├── evaluate.py             # Evaluation pipeline
│   ├── plot_rd.py              # RD curves and BD-Rate
│   ├── dataset/
│   │   ├── data.py             # KodakDataset, CLICEvalDataset
│   │   ├── download_kodak.py
│   │   └── download_clic.py
│   └── video/
│       ├── optical_flow.py     # RAFT-Small wrapper + flow compression
│       ├── warp.py             # Differentiable bilinear warping
│       ├── video_codec.py      # VideoCodec (I + P frames)
│       └── video_dataset.py    # SyntheticVideoDataset, FolderVideoDataset
└── results/                    # Generated JSON (not in git)
    ├── rd_kodak.json
    └── rd_clic.json
```

---

## Quick start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline

Open **`main.ipynb`** from the project root and run all cells. The notebook will:

- evaluate Hyperprior, JPEG, and WebP on Kodak and CLIC;
- show rate-distortion plots;
- save results to `results/rd_kodak.json` and `results/rd_clic.json`.

---

## Video compression extension

The project also includes a **motion-compensated video codec** in `toolbox/video/` and a demo notebook `video_compression.ipynb`.

### Architecture

A video sequence is split into **GOPs** (groups of pictures).  The first frame of each GOP is an **I-frame**, compressed directly with the image hyperprior.  All other frames are **P-frames** that use motion compensation:

```
P-frame pipeline
────────────────
prev_recon ──┐
             ├──► RAFT optical flow ──► warp(prev_recon, flow) ──► prediction
frame_t    ──┘                                                           |
                                                     frame_t − prediction = residual
                                                                         |
                                                       Hyperprior(residual) ──► residual_hat
                                                                         |
                                                  prediction + residual_hat = frame_hat
```

The residual has much less energy than the raw frame, so it needs fewer bits.

### Modules

| File | Role |
|------|------|
| `toolbox/video/optical_flow.py` | RAFT-Small wrapper + JPEG flow compression proxy |
| `toolbox/video/warp.py` | Differentiable bilinear warping with `grid_sample` |
| `toolbox/video/video_codec.py` | `VideoCodec` class — I-frame + P-frame encode/decode |
| `toolbox/video/video_dataset.py` | `SyntheticVideoDataset` (panning from a still image) and `FolderVideoDataset` |

### Run the demo

Open `video_compression.ipynb`. It uses a single Kodak image to create a synthetic panning video, runs both the MJPEG baseline and the motion-compensated codec, and shows per-frame plots, optical flow visualisation, error animations, and side-by-side reconstruction playback.

### Note on flow compression

In this demo, optical flow is compressed as two JPEG grayscale images (one per channel).  This is a simple proxy.  In a full learned video codec (DVC, DCVC), the flow is also compressed with a learned entropy model.

### Video results (16 frames, synthetic pan)

Demo settings: **quality 3**, **GOP size 8**, **256×384**, base image `kodim23.png`, camera pan **3 px/frame** right + **1 px/frame** down. Run on **CPU**.

| Codec | Avg bpp | Avg PSNR (dB) | I-frame bpp | P-frame bpp |
|-------|:-------:|:-------------:|:-----------:|:-----------:|
| MJPEG (Hyperprior intra) | **0.224** | **32.34** | — | — |
| Video codec (I + P) | 1.153 | 24.54 | 0.233 | 1.284 |

![Per-frame PSNR — video codec vs MJPEG](docs/video_psnr.png)

![Per-frame bitrate — residual + flow](docs/video_bpp.png)

#### Analysis

**I-frames work as expected.** The first frame of each GOP (frames 0 and 8) uses the same image codec as MJPEG. Bitrate is similar (**~0.23 bpp**) and PSNR is close to **32 dB**.

**P-frames are dominated by flow cost.** The residual alone is small (**~0.28 bpp**), which shows that motion prediction works. But the JPEG flow proxy adds **~0.9–1.4 bpp** per P-frame. Total P-frame bitrate (**~1.28 bpp**) is much higher than MJPEG (**~0.22 bpp**).

**Quality drops on P-frames.** PSNR falls to **~23 dB** on P-frames because:
- the reference frame is already lossy (error propagation);
- the JPEG flow proxy is imprecise;
- residual compression adds more distortion.

**Conclusion.** This demo shows the **full motion-compensation pipeline** (RAFT flow → warp → residual → Hyperprior), but it does **not** beat intra-only compression yet. A real learned video codec would use a **learned flow entropy model** (not JPEG) and **joint training** of all components. See `video_compression.ipynb` for animations and step-by-step visualisation.

To regenerate the figures:
```bash
python docs/generate_video_plots.py
```

---

## How the model works

```
Image x  →  g_a  →  latent y  →  quantisation  →  bitstream
                  ↘  h_a  →  z (hyperprior)  →  bitstream
Bitstreams  →  h_s  →  σ  →  decoder g_s  →  reconstructed image x̂
```

The **hyperprior** sends side information about the scale of the latent coefficients. The entropy coder uses a Gaussian model **N(0, σ²)** that adapts to each image region. This gives better compression than fixed transforms like JPEG at similar PSNR.

---

## Generated files (not in git)

| Path | Content |
|------|---------|
| `data/kodak/` | 24 Kodak PNG images |
| `data/clic/train/` | CLIC training images |
| `results/*.json` | Numeric evaluation results |
| `results/reconstructed/` | Reconstructed images per quality |

---

## References

- Ballé et al. (2018). *Variational image compression with a scale hyperprior.* ICLR.
- Begaint et al. (2020). *CompressAI: a PyTorch library and evaluation platform for end-to-end compression research.* [arXiv:2011.03029](https://arxiv.org/abs/2011.03029)

## License

MIT — see [LICENSE](LICENSE).
