# Civitai Upload Pack — Kraken R1 (LoRA for Qwen-Image-2.1)

## Upload File
- **File on `newdev`:** `/home/xtat/dpo_train/study5_remove/release_kraken_r1/pytorch_lora_weights.safetensors` (`160.1 MiB`, BF16, rank-32, alpha-32)
- **SHA256:** `f9fc9b76494383790fee2a04369bd101551ea02661154f315fdee0f9e6b2d77e`

## Civitai Form Fields
- **Model Name:** `Kraken R1 — Self-Play RL & Counterfactual Edit LoRA (Qwen-Image-2.1)`
- **Type:** `LoRA`
- **Base Model:** `Qwen-Image-2.1` (Other / Qwen-Image)
- **Trigger Words:** *(None required)*
- **Recommended Weight:** `1.0` (works cleanly from `0.7` to `1.0`, stacks with 8-step Turbo LoRA at `[1.0, 1.0]`, and transfers to 28-step CFG 4.0 base)
- **License / Permissions:** Non-Commercial Research Only (`Qwen Research License Agreement` — **Built with Qwen**)
- **Tags:** `qwen-image-2.1`, `rl`, `dpo`, `grpo`, `editing`, `object-removal`, `photorealism`, `composition`, `lora`

## Gallery Images (Ready in `/home/xtat/kraken-r1/assets/`)
1. `og-card.png` (Hero benchmark card)
2. `pc_ge_00548_base.webp` vs `pc_ge_00548_aligned.webp` (*"a photo of a yellow bicycle and a red motorcycle"*)
3. `pc_ge_00483_base.webp` vs `pc_ge_00483_aligned.webp` (*"a photo of a red umbrella and a blue couch"*)
4. `pc_ge_00080_base.webp` vs `pc_ge_00080_aligned.webp` (*"a photo of a bench and a sports ball"*)
5. `pc_ge_00114_base.webp` vs `pc_ge_00114_aligned.webp` (*"a photo of a scissors and a bowl"*)

## Description (Copy-Paste)
**Built with Qwen.** **Kraken R1** is a rank-32 post-training LoRA for **Qwen-Image-2.1**, trained at home on a single 24 GB GPU with zero human labels across a 3-stage continual chain (`Spatial-v1 → GRPO-R1 self-play RL → EditRemove-v1 counterfactual edit QLoRA`).

Works at **0 extra inference steps** (stacks cleanly at `1.0` alongside the 8-step Turbo LoRA, and transfers directly to full 28-step CFG 4.0 inference).

### Verified Benchmarks (Identical Seeds)
- **HPDv2-40 Aesthetics:** `29.27 → 30.76` HPSv2.1 (`+1.49`, past FLUX.1 [dev] `30.60`), `22.23 → 22.51` PickScore (`+0.28`), `28.88 → 28.93` CLIP (`+0.05` above Base — zero trade-off)
- **Full Official GenEval-553 (N=553):** `two_object` `58.59% → 71.72%` (**+13.13%**, exact McNemar `p = 0.0044`); overall `51.90% → 55.15%` (`cat-avg 56.70%`)
- **Unseen `SigLIP-SO400M` (N=40):** `18.72 → 18.79` (all-time high, zero Goodharting)
- **Unseen `GEdit-Bench-60`:** `18.90 → 19.53` CLIP-Text (`+0.63`, `0/60` no-ops); `+69%` stronger `subject-remove` action with `94.3%` background preservation

Full research report, McNemar tables & disclosures: https://fracklabs.ai/evals/
Code & raw eval JSONs: https://github.com/infectedresearch/kraken-r1
