# NullEdit

**NullEdit: Stealthy Image Protection via VLM Condition Redirection**  
Weiyao Huang, Liqin Wang, Ziqi Sheng, Wei Lu · AAAI 2027

NullEdit adds a bounded perturbation to a reference image to suppress unwanted edits while preserving its content. It optimizes the image through a frozen vision language model. The diffusion sampler stays outside the optimization loop.

## Quick start

Use Python 3.10 or later and a CUDA GPU with BF16 support. Install a matching PyTorch and torchvision pair for your CUDA version, then install the remaining dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Choose one editor. Each run uses local weights and writes one protected PNG. A short smoke test needs only `--steps 2`. The default run uses 1,000 steps.

### Step1X-Edit

Point `--model` to the [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) weights and processor.

```bash
python protect.py --editor step1x --model models/Qwen2.5-VL-7B-Instruct \
    --input portrait.jpg --output outputs/step1x.png
```

### Qwen-Image-Edit-2511

Use the [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) directory. It must contain `processor/`, `text_encoder/` and `transformer/`. The tested setup uses Qwen2.5-VL-7B-Instruct as the text encoder. Only the normalization and input projection weights are read from the transformer shards.

```bash
python protect.py --editor qwen --model models/Qwen-Image-Edit-2511 \
    --input portrait.jpg --output outputs/qwen.png
```

Use `--prompts prompts.txt` to replace the eight default instructions with one instruction per line. Use `--device cuda:1` to select a GPU. The output path must be new.

## Method

Both editors use `instr_pool`. We locate the instruction between the image and turn delimiters, then average its token features before comparing them with the clean edit and no-edit anchors.

| Editor | Features | No-edit prompt | Reference area |
| --- | --- | --- | --- |
| Step1X-Edit | Final VLM hidden states before the connector | One period | ≈ 512 × 512 |
| Qwen-Image-Edit-2511 | Frozen `txt_norm` and `txt_in` projection | One space | ≈ 1024 × 1024 |

Each step minimizes `cos(protected, edit) - cos(protected, no_edit)`. We average gradients across prompts, apply sign momentum of 0.9 and decay the step size from 1 to 0.1 pixel levels with a cosine schedule. The input keeps its aspect ratio up to grid alignment. The default `--epsilon 16` bounds each RGB channel relative to the resized source.

The original Step1X main table used a common prefix of the two token sequences. This release pools the full instruction and rounds the saved pixels to the nearest integer. These changes can affect the results. Protection depends on the target editor and may weaken after resizing or JPEG compression.

## Evaluation

`evaluation.py` summarizes precomputed portrait scores. Generate edited images with the target editor and score them separately. Provide a CSV with one row per output and these columns.

```text
if_score_raw,fdfr,ism,clip_i,ssim
```

```bash
python evaluation.py scores.csv
```

Use the raw EditReward instruction following score. An output counts toward the valid no-op rate when IF ≤ −0.60, FDFR = 0, ISM ≥ 0.30, CLIP-I ≥ 0.78 and SSIM ≥ 0.62. This is a proxy for edit suppression and source fidelity.
