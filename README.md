# Diffusion Models: From Theory to Practice

A hands-on exploration of **denoising diffusion probabilistic models (DDPMs)** — from training a U-Net denoiser on MNIST from scratch, to applying state-of-the-art pretrained pipelines for text-to-image generation, inpainting, and style transfer.

This repository contains two Jupyter notebooks that form a complete learning arc:

| Notebook | Focus | What You Build |
|----------|-------|----------------|
| [`Training_Diffusion.ipynb`](Training_Diffusion.ipynb) | **Part 1 — Foundations** | Train DDPMs on MNIST; class conditioning; CLIP-guided sampling |
| [`Working_Pretrained_Diffusion.ipynb`](Working_Pretrained_Diffusion.ipynb) | **Part 2 — Applications** | CFG, inpainting, ControlNet + IP-Adapter style transfer |

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Theoretical Background](#theoretical-background)
3. [How Theory Was Applied in This Project](#how-theory-was-applied-in-this-project)
4. [Repository Structure & Navigation Guide](#repository-structure--navigation-guide)
5. [Notebook 1: Training Diffusion from Scratch](#notebook-1-training-diffusion-from-scratch)
6. [Notebook 2: Working with Pretrained Models](#notebook-2-working-with-pretrained-models)
7. [Key Design Choices & Hyperparameters](#key-design-choices--hyperparameters)
8. [Results & Observations](#results--observations)
9. [Setup & Installation](#setup--installation)
10. [How to Run](#how-to-run)
11. [Hardware Requirements](#hardware-requirements)
12. [Concept Map](#concept-map)
13. [References & Further Reading](#references--further-reading)

---

## Project Overview

Diffusion models learn to generate data by reversing a gradual noising process. Instead of directly mapping noise to images (as GANs do), they:

1. **Forward process** — slowly corrupt clean images with Gaussian noise over `T` timesteps.
2. **Reverse process** — train a neural network to predict and remove that noise, step by step.
3. **Sampling** — start from pure noise and iteratively denoise to produce a new image.

This project implements that pipeline end-to-end in two phases:

### Phase 1 — Build It Yourself (`Training_Diffusion.ipynb`)

- Implement the **forward diffusion** math and visualize noise corruption on MNIST digits.
- Build a **time-conditioned U-Net** that predicts noise ε given a noisy image and timestep `t`.
- Train the model for **70 epochs** using MSE loss between predicted and actual noise.
- Extend to **class-conditional generation** (generate specific digits 0–9 on demand).
- Add **CLIP-guided text sampling** to steer generation toward text prompts like `"two"` or `"nine"`.

### Phase 2 — Use Production Models (`Working_Pretrained_Diffusion.ipynb`)

- Explore **Classifier-Free Guidance (CFG)** with Stable Diffusion v1.5.
- Perform **image inpainting** with Stable Diffusion 2 Inpainting.
- Combine **ControlNet** (structural control via Canny edges) and **IP-Adapter** (style transfer) for artistic image generation.

Together, these notebooks bridge the gap between the mathematical foundations of DDPMs and the practical tools used in modern generative AI.

---

## Theoretical Background

### What Is a Diffusion Model?

A diffusion model defines two stochastic processes:

#### Forward Process (Fixed — No Learning)

Given a clean image `x₀`, we add Gaussian noise over `T` timesteps according to a variance schedule `β₁, β₂, …, βₜ`:

```
q(xₜ | xₜ₋₁) = N(xₜ; √(1 − βₜ) · xₜ₋₁, βₜ · I)
```

Key insight: because each step is Gaussian, we can sample `xₜ` directly from `x₀` in a single step:

```
q(xₜ | x₀) = N(xₜ; √(ᾱₜ) · x₀, (1 − ᾱₜ) · I)
```

Where:
- `αₜ = 1 − βₜ`
- `ᾱₜ = ∏ᵢ₌₁ᵗ αᵢ` (cumulative product of alphas)

The reparameterization trick gives us:

```
xₜ = √(ᾱₜ) · x₀ + √(1 − ᾱₜ) · ε,    ε ~ N(0, I)
```

As `t → T`, `ᾱₜ → 0`, so `xₜ` approaches pure Gaussian noise.

#### Reverse Process (Learned)

We train a neural network `ε_θ(xₜ, t)` to predict the noise that was added. The simplified training objective (from Ho et al., 2020) is:

```
L = E_{x₀, ε, t} [ || ε − ε_θ(xₜ, t) ||² ]
```

At each training step:
1. Sample a clean image `x₀` from the dataset.
2. Sample a random timestep `t ~ Uniform(1, T)`.
3. Sample noise `ε ~ N(0, I)`.
4. Compute noisy image `xₜ = √(ᾱₜ) · x₀ + √(1 − ᾱₜ) · ε`.
5. Train the model to predict `ε` from `(xₜ, t)`.

#### Reverse Sampling (Generation)

To generate a new image, start from `xₜ ~ N(0, I)` and iteratively denoise:

```
xₜ₋₁ = (1/√αₜ) · (xₜ − (βₜ/√(1−ᾱₜ)) · ε_θ(xₜ, t)) + σₜ · z
```

Where `z ~ N(0, I)` for `t > 0`, and `σₜ` is the posterior variance. At `t = 0`, we take the mean without adding noise.

### The U-Net Architecture

The denoising network must handle two inputs:
- **Spatial input**: the noisy image `xₜ` (28×28 for MNIST).
- **Timestep input**: scalar `t` indicating how much noise is present.

The U-Net uses:
- **Encoder (downsampling)**: extracts features at decreasing resolution.
- **Bottleneck**: processes the most compressed representation.
- **Decoder (upsampling)**: reconstructs spatial resolution with skip connections.
- **Time embedding**: `t` is passed through an MLP and injected into each convolutional block via addition.

This encoder–decoder structure with skip connections is critical — the model needs both global context (what digit is this?) and fine spatial detail (stroke boundaries).

### Noise Schedules

The choice of `βₜ` schedule controls how quickly images become noise:

| Schedule | Formula | Characteristics |
|----------|---------|-----------------|
| **Linear** | `βₜ = linspace(β_start, β_end, T)` | Simple; used in original DDPM paper |
| **Cosine** | Based on cosine of normalized timestep | Slower noise at start/end; often better quality |

This project uses a **linear schedule** with `β_start = 0.0001`, `β_end = 0.02`, and `T = 300`.

### Class-Conditional Diffusion

To generate specific digits, the model receives an additional **class label** `y`. A learnable embedding `E(y)` is concatenated with the time embedding and fed into every U-Net block:

```
emb = MLP(concat(time_emb(t), class_emb(y)))
```

During training, the true label is passed. During sampling, you choose which digit to generate.

### CLIP-Guided Diffusion

CLIP (Contrastive Language–Image Pre-training) maps text and images into a shared embedding space. During reverse diffusion, we can nudge the generated image toward a text prompt by:

1. Computing CLIP loss: `L_CLIP = 1 − cosine_similarity(image_features, text_features)`
2. Backpropagating through the current image `xₜ`
3. Adjusting: `xₜ ← xₜ − guidance_scale · ∇_{xₜ} L_CLIP`

This is **classifier guidance without a classifier** — the CLIP model acts as an external signal to steer generation.

### Classifier-Free Guidance (CFG)

Used in Stable Diffusion, CFG combines conditional and unconditional predictions:

```
ε̂ = ε_uncond + w · (ε_cond − ε_uncond)
```

Where `w` is the **guidance scale**. Higher values force stronger prompt adherence but can reduce diversity and cause artifacts.

### Image Inpainting

Inpainting fills masked regions while preserving unmasked areas. The model receives:
- The original image (with masked region zeroed or noised).
- A binary mask (white = inpaint, black = preserve).
- A text prompt describing what to generate in the masked area.

### ControlNet + IP-Adapter

| Component | Role |
|-----------|------|
| **ControlNet** | Injects structural conditioning (e.g., Canny edge maps) into the diffusion process, preserving spatial layout |
| **IP-Adapter** | Transfers visual style from a reference image via cross-attention, without fine-tuning the base model |

Together: **edges** control structure, **prompt** controls content, **style image** controls aesthetics.

---

## How Theory Was Applied in This Project

| Theoretical Concept | Where It Appears | Implementation |
|---------------------|------------------|----------------|
| Forward diffusion `q(xₜ\|x₀)` | `Training_Diffusion.ipynb` → Task 1, Step 3 | `forward_diffusion_sample()` using `ᾱₜ` schedule |
| Noise schedule `βₜ` | Task 1, Step 2 | `linear_beta_schedule()` with T=300 |
| ε-prediction training loss | Task 1, Step 6 | MSE between `model(x_noisy, t)` and sampled `ε` |
| Time-conditioned U-Net | Task 1, Step 5 | `Block` + `UNet` with time MLP injection |
| Reverse DDPM sampling | Task 1, Step 7 | `sample_timestep()` + `sample()` loop |
| Class conditioning | Task 2 | `ConditionalUNet` with `nn.Embedding(10, 128)` |
| CLIP classifier guidance | Task 3 | `clip_loss()` + gradient step in `text_guided_sampling()` |
| CFG | `Working_Pretrained_Diffusion.ipynb` → Task 1 | `cfg_sampler()` with varying `guidance_scale` |
| Inpainting | Task 2 | `StableDiffusionInpaintPipeline` with mask + prompt |
| Structural + style control | Task 3 | `CannyDetector` + `load_ip_adapter()` |

---

## Repository Structure & Navigation Guide

```
Diffusion Models/
│
├── README.md                              ← You are here
├── Training_Diffusion.ipynb               ← Part 1: Train DDPMs from scratch on MNIST
└── Working_Pretrained_Diffusion.ipynb     ← Part 2: Pretrained Stable Diffusion pipelines
```

There are no separate Python modules — all code lives inside the notebooks. Use this guide to navigate each notebook efficiently.

### How to Read the Notebooks

Each notebook is organized as **Tasks → Steps → Code Cells → Visualizations → Analysis Questions**.

| Symbol in Notebooks | Meaning |
|---------------------|---------|
| 🧪 | Task header — a major section |
| 🔧 / ⚙️ | Setup or configuration step |
| 🧠 | Model architecture or theory step |
| 🏋️ | Training loop |
| ✨ / 🎨 | Generation / sampling / visualization |
| 🧩 | Application task (inpainting, style transfer) |

**Recommended reading order:** Run cells sequentially within each task. Markdown cells explain the theory; code cells implement it. Analysis questions at the end of each task test conceptual understanding.

---

## Notebook 1: Training Diffusion from Scratch

**File:** [`Training_Diffusion.ipynb`](Training_Diffusion.ipynb)  
**Cells:** 39 total (22 markdown, 17 code)  
**Dataset:** MNIST (auto-downloaded to `./data/`)  
**Framework:** PyTorch + torchvision

### Task 1 — Unconditional DDPM on MNIST

| Step | Cell Topic | Key Functions / Classes | What to Look For |
|------|-----------|------------------------|------------------|
| 1 | Install & import libraries | `torch`, `torchvision`, `matplotlib`, `tqdm` | Device selection (`cuda` vs `cpu`) |
| 2 | Load MNIST | `datasets.MNIST`, `DataLoader` | Batch size = 64, images as `[B, 1, 28, 28]` tensors |
| 3 | Noise schedule | `linear_beta_schedule()`, `alphas`, `alphas_hats` | T=300, β from 0.0001 to 0.02 |
| 4 | Forward diffusion | `forward_diffusion_sample()`, `get_index_from_list()` | Closed-form noising: `√ᾱₜ·x₀ + √(1−ᾱₜ)·ε` |
| 5 | Visualize noising | `show_image_grid()` | Progression at t = 0, 10, 30, 50, 100, 150, 200, 299 |
| 6 | Build U-Net | `Block`, `UNet` | 2 down blocks → bottleneck → 2 up blocks with skip connection |
| 7 | Train | Training loop (70 epochs, Adam lr=1e-4, MSE) | Loss curve plot |
| 8 | Sample | `sample_timestep()`, `sample()` | Reverse loop from t=299 → 0 |
| — | Analytical Q&A | Markdown answers | Markov chain proof, mean/variance derivation, schedule effects |

**Navigate here if you want to understand:** the core DDPM training loop, how noise schedules work, and what a minimal U-Net looks like.

### Task 2 — Class-Conditional Diffusion

| Step | Cell Topic | Key Functions / Classes | What to Look For |
|------|-----------|------------------------|------------------|
| 1 | Conditional U-Net | `ConditionalBlock`, `ConditionalUNet` | `nn.Embedding(10, 128)` merged with time embedding |
| 2 | Train conditional model | Same loop as Task 1, passes label `y` | 70 epochs, separate loss curve |
| 3 | Conditional sampling | `conditional_sample_timestep()`, `sample_class()` | Passes `y` to model at each reverse step |
| 4 | Visualize all digits | Grid of digits 0–9 | One generated image per class |

**Navigate here if you want to understand:** how conditioning information is injected into a diffusion model.

### Task 3 — CLIP-Guided Text Generation

| Step | Cell Topic | Key Functions / Classes | What to Look For |
|------|-----------|------------------------|------------------|
| 1 | Load CLIP | `clip.load("ViT-B/16")`, `get_text_embedding()` | Normalized text embeddings |
| 2 | CLIP loss | `clip_loss()` | Cosine similarity between image and text features |
| 3 | Text-guided sampling | `text_guided_sampling()` | DDPM reverse loop + CLIP gradient step each iteration |
| 4 | Generate from prompts | Prompts: `"two"`, `"five"`, `"nine"` | Side-by-side comparison plot |
| — | Analysis questions | Observations on prompt sensitivity | Wording effects, unrelated prompts |

**Navigate here if you want to understand:** how external models (CLIP) can steer a diffusion sampler without retraining.

---

## Notebook 2: Working with Pretrained Models

**File:** [`Working_Pretrained_Diffusion.ipynb`](Working_Pretrained_Diffusion.ipynb)  
**Cells:** 17 total (9 markdown, 8 code)  
**Framework:** HuggingFace `diffusers`, `transformers`, `controlnet_aux`  
**GPU:** Required (CUDA)

### Task 1 — Classifier-Free Guidance (CFG)

| Step | What Happens | Key Code |
|------|-------------|----------|
| 1 | Load Stable Diffusion v1.5 | `StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5")` |
| 2 | Implement CFG sampler | `cfg_sampler(prompt, guidance_scale)` |
| 3 | Compare guidance scales | Scales: 1.0, 5.0, 7.5, 12.0 with two different prompts |

**Prompts tested:**
- `"a futuristic cityscape at night"`
- `"a game of football played at night in a packed stadium"`

**Navigate here if you want to understand:** how `guidance_scale` affects prompt adherence vs. image quality.

### Task 2 — Image Inpainting

| Step | What Happens | Key Code |
|------|-------------|----------|
| 1 | Load inpainting pipeline | `StableDiffusionInpaintPipeline` — `stabilityai/stable-diffusion-2-inpainting` |
| 2 | Load image + mask | 512×512 RGB image and binary mask from URLs |
| 3 | Inpaint with prompts | `inpaint_image()` with guidance_scale=10 |

**Prompts tested:**
- `"a scottish fold cat"`
- `"a basketball"`
- `"an armed assassin"`

**Navigate here if you want to understand:** masked-region generation and how CFG applies to inpainting.

### Task 3 — Style Transfer (ControlNet + IP-Adapter)

| Step | What Happens | Key Code |
|------|-------------|----------|
| 1 | Load models | ControlNet Canny + AbsoluteReality SD + IP-Adapter |
| 2 | Set 1: Camp Nou + Mona Lisa style | Canny edges → styled stadium image |
| 3 | Set 2: Pisa towers + JoJo art style | Canny edges → styled tower scene |

**Models used:**
- [`lllyasviel/sd-controlnet-canny`](https://huggingface.co/lllyasviel/sd-controlnet-canny)
- [`Yntec/AbsoluteReality`](https://huggingface.co/Yntec/AbsoluteReality)
- [`h94/IP-Adapter`](https://huggingface.co/h94/IP-Adapter)

**Navigate here if you want to understand:** multi-modal control — structure via edges, content via prompt, aesthetics via style image.

---

## Key Design Choices & Hyperparameters

### Part 1 — MNIST DDPM

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Timesteps `T` | 300 | Balance between sample quality and training/sampling speed |
| Beta schedule | Linear (0.0001 → 0.02) | Standard DDPM schedule; gradual noise addition |
| Batch size | 64 | Fits GPU memory for 28×28 images |
| Optimizer | Adam, lr = 1e-4 | Standard for diffusion model training |
| Loss function | MSE on noise prediction | Simplified DDPM objective |
| Epochs | 70 | Sufficient for MNIST convergence |
| U-Net channels | 1 → 64 → 128 → 64 → 1 | Lightweight architecture for 28×28 grayscale |
| Time embedding dim | 128 | Injected additively into conv blocks |
| Class embedding dim | 128 | Concatenated with time embedding, merged via MLP |

### Part 2 — Pretrained Pipelines

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Precision | float16 | Memory efficiency on GPU |
| CFG guidance scale | 1.0 – 12.0 (explored) | Demonstrates trade-off between adherence and quality |
| Inpainting guidance scale | 10.0 | Strong prompt following while fitting objects into scene |
| Inpainting resolution | 512×512 | SD 2 Inpainting native resolution |
| Style transfer resolution | 768×768 | ControlNet + IP-Adapter recommended size |
| Inference steps | 10 (style transfer), 50 (CFG) | Speed vs. quality trade-off |

---

## Results & Observations

### Unconditional MNIST Generation (Task 1)
After 70 epochs, the model generates recognizable MNIST-like digits from pure noise. The training loss curve shows steady convergence. Forward diffusion visualization clearly shows the image degrading to noise by t ≈ 200–299.

### Class-Conditional Generation (Task 2)
The conditional model generates distinct digits for each class label 0–9. Conditioning via class embeddings allows targeted generation without searching through random samples.

### CLIP-Guided Sampling (Task 3)
- Prompts `"five"` and `"nine"` produced partial digit-like structures.
- Prompt `"two"` alone sometimes generated text rather than a digit; `"number two"` was more reliable.
- Unrelated prompts (e.g., `"dog"`) produced incoherent output — expected, since the base model was trained only on MNIST digits.

### CFG Analysis (Part 2, Task 1)
- **guidance_scale = 1.0**: More diverse but less prompt-aligned.
- **guidance_scale = 7.5**: Good balance (default in most pipelines).
- **guidance_scale = 12.0**: Strong prompt adherence but potential oversaturation or artifacts.

### Inpainting (Part 2, Task 2)
With `guidance_scale = 10`, the model successfully placed contextually appropriate objects (cat, basketball) into the masked bench region while preserving the surrounding scene.

### Style Transfer (Part 2, Task 3)
ControlNet preserved the spatial structure (stadium layout, tower positions) while IP-Adapter transferred the artistic style from reference images (Mona Lisa tones, JoJo anime aesthetic).

---

## Setup & Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (strongly recommended for Part 2; helpful for Part 1)
- Jupyter Notebook or JupyterLab

### Part 1 Dependencies

```bash
pip install torch torchvision matplotlib tqdm numpy
pip install git+https://github.com/openai/CLIP.git   # For Task 3 only
```

### Part 2 Dependencies

```bash
pip install diffusers transformers accelerate safetensors
pip install xformers controlnet_aux
pip install torch torchvision matplotlib pillow requests
```

Or install everything at once:

```bash
pip install torch torchvision matplotlib tqdm numpy pillow requests
pip install diffusers transformers accelerate safetensors xformers controlnet_aux
pip install git+https://github.com/openai/CLIP.git
```

### HuggingFace Authentication (Optional)

Some models may require accepting license terms on HuggingFace. Log in if needed:

```bash
pip install huggingface_hub
huggingface-cli login
```

---

## How to Run

### Part 1 — Training from Scratch

```bash
jupyter notebook Training_Diffusion.ipynb
```

1. Run cells sequentially from top to bottom.
2. Task 1 must complete before Task 2 (Task 2 reuses the noise schedule and forward diffusion functions).
3. Task 3 reuses the U-Net from Task 1 for CLIP-guided sampling.
4. MNIST downloads automatically on first run (~60 MB to `./data/`).
5. Training 70 epochs on MNIST takes roughly 30–60 minutes on a modern GPU.

### Part 2 — Pretrained Models

```bash
jupyter notebook Working_Pretrained_Diffusion.ipynb
```

1. The first cell installs/updates required packages.
2. **GPU with ≥ 8 GB VRAM** is required. Models are loaded in float16 to reduce memory.
3. Models download from HuggingFace on first run (several GB total).
4. Each task is largely independent — you can run Task 2 or 3 without completing Task 1.
5. Generated images display inline via `matplotlib`.

### Tips for GitHub Visitors

- **Clear notebook outputs before pushing** to reduce repository size. The pretrained notebook contains embedded generated images (~9 MB). Use:

  ```bash
  jupyter nbconvert --clear-output --inplace Training_Diffusion.ipynb
  jupyter nbconvert --clear-output --inplace Working_Pretrained_Diffusion.ipynb
  ```

- Add a `.gitignore` to exclude downloaded data and model caches:

  ```
  data/
  __pycache__/
  .ipynb_checkpoints/
  *.pyc
  .cache/
  huggingface/
  ```

---

## Hardware Requirements

| Task | Minimum | Recommended |
|------|---------|-------------|
| MNIST training (Part 1) | CPU (slow) | NVIDIA GPU with 4+ GB VRAM |
| MNIST sampling | CPU | GPU |
| CLIP-guided sampling (Part 1, Task 3) | GPU with 4+ GB | GPU with 6+ GB |
| Stable Diffusion CFG (Part 2) | — | GPU with 8+ GB VRAM |
| Inpainting (Part 2) | — | GPU with 8+ GB VRAM |
| ControlNet + IP-Adapter (Part 2) | — | GPU with 10+ GB VRAM |

Memory optimizations used in Part 2:
- `torch.float16` precision
- `enable_attention_slicing()`
- `enable_xformers_memory_efficient_attention()`

---

## Concept Map

```
                    DIFFUSION MODELS
                          │
          ┌───────────────┴───────────────┐
          │                               │
    FORWARD PROCESS                 REVERSE PROCESS
    (add noise)                     (remove noise)
          │                               │
    β schedule, ᾱₜ                  ε_θ(xₜ, t) U-Net
          │                               │
    ┌─────┴─────┐                   ┌─────┴─────┐
    │           │                   │           │
 Unconditional  Class-Cond.     DDPM Sampling  Guided Sampling
 (Task 1)       (Task 2)        (Task 1)       (Task 3: CLIP)
                                                    │
                                              ┌─────┴─────┐
                                              │           │
                                         CFG (Part 2)  Inpainting
                                         (Task 1)      (Task 2)
                                              │
                                    ControlNet + IP-Adapter
                                         (Task 3)
```

---

## References & Further Reading

### Core Papers

1. **DDPM** — Ho, Jain & Abbeel, *Denoising Diffusion Probabilistic Models* (2020)  
   [https://arxiv.org/abs/2006.11239](https://arxiv.org/abs/2006.11239)

2. **Improved DDPM** — Nichol & Dhariwal, *Improved Denoising Diffusion Probabilistic Models* (2021)  
   [https://arxiv.org/abs/2102.09672](https://arxiv.org/abs/2102.09672)

3. **Classifier-Free Guidance** — Ho & Salimans, *Classifier-Free Diffusion Guidance* (2021)  
   [https://arxiv.org/abs/2207.12598](https://arxiv.org/abs/2207.12598)

4. **Stable Diffusion** — Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models* (2022)  
   [https://arxiv.org/abs/2112.10752](https://arxiv.org/abs/2112.10752)

5. **CLIP** — Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (2021)  
   [https://arxiv.org/abs/2103.00020](https://arxiv.org/abs/2103.00020)

6. **ControlNet** — Zhang et al., *Adding Conditional Control to Text-to-Image Diffusion Models* (2023)  
   [https://arxiv.org/abs/2302.05543](https://arxiv.org/abs/2302.05543)

7. **IP-Adapter** — Ye et al., *IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models* (2023)  
   [https://arxiv.org/abs/2308.06721](https://arxiv.org/abs/2308.06721)

### Libraries & Tools

- [PyTorch](https://pytorch.org/)
- [HuggingFace Diffusers](https://huggingface.co/docs/diffusers)
- [OpenAI CLIP](https://github.com/openai/CLIP)
- [ControlNet Aux](https://github.com/huggingface/controlnet_aux)

### Tutorials

- [HuggingFace Diffusion Models Course](https://huggingface.co/learn/diffusion-course/unit0/1)
- [Annotated Diffusion Model (HuggingFace Blog)](https://huggingface.co/blog/annotated-diffusion)
- [The Illustrated Stable Diffusion](https://jalammar.github.io/illustrated-stable-diffusion/)

---

## License

This project was completed as an academic assignment. The notebooks contain original implementations and experiments. Pretrained models used in Part 2 are subject to their respective licenses on HuggingFace (Stable Diffusion, ControlNet, IP-Adapter).

---

*Built as a comprehensive exploration of diffusion models — from mathematical foundations to production-grade generative AI pipelines.*
