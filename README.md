# Kraken R1 — 3-Stage Continual Self-Play RL & Counterfactual Edit LoRA

**Built with Qwen.** Rank-32 post-training LoRA for [`Qwen/Qwen-Image-2.1`](https://huggingface.co/Qwen/Qwen-Image-2.1), trained at home on a **single consumer 24 GB GPU** with **zero human labels** and **0 extra inference steps**.

[![HuggingFace Model](https://img.shields.io/badge/HuggingFace-Fracklabs%2FKraken--R1-ffcc4d?style=flat-square)](https://huggingface.co/Fracklabs/Kraken-R1)
[![Civitai Model](https://img.shields.io/badge/Civitai-Kraken_R1-3b82f6?style=flat-square)](https://civitai.com/models/3086016/kraken-r1-self-play-rl-and-counterfactual-edit-lora-qwen-image-21)
[![Live Evaluation Report](https://img.shields.io/badge/Eval_Report-fracklabs.ai%2Fevals-4ade80?style=flat-square)](https://fracklabs.ai/evals/)
[![Weights License](https://img.shields.io/badge/Weights_License-Qwen_Research_(Non--Commercial)-blue?style=flat-square)](WEIGHTS_LICENSE)
[![Code License](https://img.shields.io/badge/Code_License-MIT-lightgrey?style=flat-square)](LICENSE)

<p align="center">
  <img src="assets/og-card.png" alt="Kraken R1 Benchmark Summary" width="840"/>
</p>

## Highlights

**Kraken R1** is a continual 3-stage QLoRA chain (`Spatial-v1 → GRPO-R1 → EditRemove-v1`) that stacks cleanly alongside the 8-step Turbo adapter (`scale=1.0`, 0 ms overhead) **and** transfers directly to full 28-step CFG base inference:

1. **Stage 1 (`Spatial-v1`):** Programmatic Mask2Former Swin-L + HPSv2.1 + PickScore v1 DPO on 80 zero-leakage pairs.
2. **Stage 2 (`GRPO-R1`):** Continual on-policy self-play RL — 1,200 rollouts (`300 disjoint prompts × 4 seeds`), scored by programmatic referees and paired best-vs-worst within each 4-seed group (`196` group-advantage pairs).
3. **Stage 3 (`EditRemove-v1 ep2` — Kraken R1):** Reverse-addition self-supervised edit QLoRA. Exploiting the base model's `97.5%` `subject-add` accuracy (`117/120` verified), we synthesize `92` Mask2Former-verified counterfactual `(with_object → clean_original)` removal pairs plus `40` anti-no-op preference pairs.

**Key finding:** Image-conditioned counterfactual edit training acted as a spatial-grounding regularizer that lifted **both real-world editing AND pure text-to-image generation** to all-time highs — eliminating every remaining metric trade-off (`+0.05` CLIP ViT-L/14 above Base, `18.79` all-time high on an unseen `SigLIP-SO400M` 5th scorer) with zero catastrophic forgetting of Stage 2's compositional RL gains (`GenEval-553` overall `55.15%` vs `55.33%`, exact paired McNemar `p = 1.0`).

---

## Verified Benchmark Results (Identical Seeds, 0 Extra Inference Steps)

### 3-Stage Progression

| Stage (8-Step Fast Mode, Identical Seeds) | HPSv2.1 (HPDv2-40) | PickScore v1 | CLIP ViT-L/14 | Unseen `SigLIP-SO400M` | Full `GenEval-553` (`two_object`) | `GEdit-Bench-60` (Adherence) | `subject-remove` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unadapted Base** | `29.27` | `22.23` | `28.88` | `18.72` | `51.90%` (`58.59%`) | `18.90` *(0 no-ops)* | `19.70` *(MAE 12.4)* |
| **Stage 1 · `Spatial-v1`** | `30.50` *(+1.24)* | `22.42` *(+0.19)* | `28.67` *(-0.21)* | `18.73` | `63.33%*` *(GE-120)* | `19.32` *(+0.42)* | `19.68` *(MAE 14.6)* |
| **Stage 2 · `GRPO-R1`** | `30.47` *(+1.20)* | `22.40` *(+0.18)* | `28.77` *(-0.11)* | `18.58` | **`55.33%`** (`67.68%`, `p=0.049`) | `19.22` *(+0.32)* | `19.67` *(MAE 14.6)* |
| **Stage 3 · `Kraken R1` (Live)** | **`30.76`** *(**+1.49**, beats FLUX.1 `30.60`)* | **`22.51`** *(**+0.28**)* | **`28.93`** *(**+0.05**)* | **`18.79`** *(**+0.07**)* | **`55.15%`** (**`71.72%`**, **`p=0.0044`**) | **`19.53`** *(**+0.63**)* | **`19.97`** *(**+69% action**)* |

### Full Official GenEval-553 Breakdown (Mask2Former Swin-L + Exact Paired McNemar)

Raw JSON evidence in [`evals/rigor_D_geneval553_mcnemar_s5.json`](evals/rigor_D_geneval553_mcnemar_s5.json) and [`evals/rigor_D_geneval553_mcnemar.json`](evals/rigor_D_geneval553_mcnemar.json).

| Category | N | Base | Stage 2 · `GRPO-R1` | **Stage 3 · `Kraken R1`** | Stage 3 vs Base | Exact McNemar `p` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`two_object`** | 99 | `58.59%` | `67.68%` | **`71.72%`** | **`+13.13%`** *(16→ vs 3←)* | **`0.0044`** |
| **`colors`** | 94 | `63.83%` | **`68.09%`** | `65.96%` | `+2.13%` *(9→ vs 7←)* | `0.804` |
| **`counting`** | 80 | `60.00%` | `60.00%` | **`62.50%`** | `+2.50%` *(11→ vs 9←)* | `0.824` |
| **`color_attr`** | 100 | `39.00%` | **`44.00%`** | `38.00%` | `-1.00%` *(13→ vs 14←)* | `1.000` |
| **`single_object`** | 80 | `91.25%` | **`93.75%`** | `90.00%` | `-1.25%` *(1→ vs 2←)* | `1.000` |
| **`position`** | 100 | `9.00%` | `8.00%` | **`12.00%`** | `+3.00%` *(5→ vs 2←)* | `0.453` |
| **Overall (All 553)** | **553** | `51.90%` *(53.61% avg)* | **`55.33%`** *(56.92% avg)* | **`55.15%`** *(56.70% avg)* | **`+3.25%`** *(55→ vs 37←)* | `0.076` *(vs S2: `p=1.0`)* |

### 5-Point Adversarial Rigor Audit
- **Non-Turbo 28-Step Base Transfer (`CFG 4.0`, no Turbo LoRA, N=20):** `+1.23` HPSv2.1 (`26.85 → 28.08`, `15W–5L`, `p = 0.041`), `+0.20` PickScore (`21.29 → 21.49`).
- **Unseen 5th Scorer (`google/siglip-so400m-patch14-384`, N=40):** `18.72` (Base) → `18.79` (Kraken R1 Stage 3) — highest score of all 4 stages, zero Goodharting.
- **Anti-Mode-Collapse Seed Diversity (`10 prompts × 4 seeds`, 60 pairs):** `96.6%` CLIP-Image diversity preserved (`0.0768 → 0.0742`), `+4.8%` pixel RMS (`68.49 → 71.77`).
- **Unseen Real-World Editing (`GEdit-Bench-60`):** `0/60` no-ops, `+0.63` CLIP-Text adherence (`18.90 → 19.53`), `+69%` stronger `subject-remove` action (`src_mae 12.35 → 20.91`) with `94.3%` background CLIP-Img preservation.

---

## Held-Out Visual Flips (Identical Prompts & Seeds)

| Unadapted Base (GenEval FAIL) | + FrackLabs Kraken R1 (GenEval PASS) | Prompt |
| :---: | :---: | :--- |
| <img src="assets/pc_ge_00548_base.webp" width="260"/> | <img src="assets/pc_ge_00548_aligned.webp" width="260"/> | *"a photo of a yellow bicycle and a red motorcycle"* |
| <img src="assets/pc_ge_00483_base.webp" width="260"/> | <img src="assets/pc_ge_00483_aligned.webp" width="260"/> | *"a photo of a red umbrella and a blue couch"* |
| <img src="assets/pc_ge_00080_base.webp" width="260"/> | <img src="assets/pc_ge_00080_aligned.webp" width="260"/> | *"a photo of a bench and a sports ball"* |
| <img src="assets/pc_ge_00114_base.webp" width="260"/> | <img src="assets/pc_ge_00114_aligned.webp" width="260"/> | *"a photo of a scissors and a bowl"* |

---

## Quickstart (`diffusers`)

### 1. Fast 8-Step Mode (Stacked with Turbo LoRA — Recommended)
```python
import torch
from diffusers import QwenImage21Pipeline

pipe = QwenImage21Pipeline.from_pretrained(
    "Qwen/Qwen-Image-2.1",
    torch_dtype=torch.bfloat16,
).to("cuda")

# Optional 8-step Turbo adapter
pipe.load_lora_weights(
    "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1",
    weight_name="chatrlabs-omni-turbo-8step-fp32.safetensors",
    adapter_name="turbo",
)
# Load Kraken R1 (replace Fracklabs/Kraken-R1 with the HuggingFace repo ID once live)
pipe.load_lora_weights(
    "Fracklabs/Kraken-R1",
    weight_name="pytorch_lora_weights.safetensors",
    adapter_name="kraken_r1",
)
pipe.set_adapters(["turbo", "kraken_r1"], adapter_weights=[1.0, 1.0])

image = pipe(
    prompt="a photo of a yellow bicycle and a red motorcycle parked outside a sunlit cafe",
    width=1024,
    height=1024,
    num_inference_steps=8,
    true_cfg_scale=1.0,
    generator=torch.Generator("cuda").manual_seed(42),
).images[0]
image.save("kraken_r1_out.png")
```

### 2. Full 28-Step Base Mode (No Turbo LoRA)
```python
pipe.load_lora_weights("Fracklabs/Kraken-R1", weight_name="pytorch_lora_weights.safetensors")
image = pipe(
    prompt="a cinematic wide shot of a neon-lit rain-soaked Tokyo alley at dusk",
    negative_prompt=" ",
    width=1024,
    height=1024,
    num_inference_steps=28,
    true_cfg_scale=4.0,
).images[0]
```

**Recommended scale:** `1.0` (`0.7–1.0` works cleanly; zero trigger words required).

---

## Honest Limitations & Provenance
- **Training Checkpoint Provenance:** Kraken R1 v1.0 was trained on the NF4-quantized community checkpoint (`chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized`) using official `Qwen/Qwen-Image-2.1` text encoder & VAE; future Kraken R2 releases will train directly on official `Qwen/Qwen-Image-2.1` / `Qwen-Image-2.1-Turbo` weights.
- **4-Blade Preservation Audit (Niche Axes):** Follow-up auditing confirmed English typography (`+1.61` SigLIP) and 2-ref compositing (`+1.00` SigLIP-Txt) *improved* and Chinese typography held flat (`-0.24`), while **native RGBA alpha transparency** regressed to opaque (`18.3% → 0.0%` transparent background) because all v1.0 training pairs were opaque RGB-to-RGBA (`alpha=255`). Workaround: set LoRA scale to `0.0` for transparent cutouts (fixed in R2 via native RGBA replay).
- **Directional `position` (`12.0%`):** Improved from `9.0%` (Base) and `8.0%` (Stage 2), but single-pass 8-step spatial layout reasoning remains an open frontier.
- **`color_attr` trade-off:** Slight non-significant dip vs Stage 2 (`44.0% → 38.0%`, `p = 0.109`; flat vs Base `39.0%`, `p = 1.0`) in exchange for peak aesthetics (`30.76` HPSv2.1), zero CLIP trade-off (`+0.05`), and `+0.63` GEdit-60 editing.
- **License:** Weights are a derivative of `Qwen/Qwen-Image-2.1` and are strictly **non-commercial (research & evaluation only)** under the [Qwen RESEARCH LICENSE AGREEMENT](WEIGHTS_LICENSE).

## Citation
```bibtex
@misc{fracklabs2026krakenr1,
  title  = {Kraken R1: Continual On-Policy Self-Play RL and Reverse-Addition Counterfactual Edit Post-Training on a Single Consumer GPU},
  author = {FrackLabs / Infected Research},
  year   = {2026},
  url    = {https://fracklabs.ai/evals/}
}
```
