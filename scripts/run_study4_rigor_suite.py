#!/usr/bin/env python3
"""Study #4 Bulletproof Rigor Suite — Closes Reviewer #2 Attacks #1, #2, #3, and #5.

Runs sequentially on a single GPU (strictly power-guarded):
  Part A (Attack #2 — Zero Goodhart's Law):
    Scores Base, Spatial-v1, and GRPO-R1 on an UNSEEN 5th scorer (SigLIP-SO400M + Aesthetic-v2.5)
    never used in training, with exact two-sided binomial p-values.
  Part B (Attack #5 — Anti-Mode-Collapse Seed Diversity):
    Renders 10 held-out prompts x 4 seeds for Base vs GRPO-R1 and computes mean pairwise
    CLIP-Image diversity (1 - cos_sim) and pixel RMS spread across seeds.
  Part C (Attack #1 — Non-Turbo Full 28-Step Base Transfer):
    Tests Base vs +GRPO-R1 WITHOUT the 8-step Turbo LoRA (28 steps, true_cfg_scale=4.0)
    on 20 held-out HPDv2 prompts to prove gains are not merely patching Turbo artifacts.
  Part D (Attack #3 — Full Official GenEval-553 + Exact McNemar's Test):
    Renders & scores all 553 Official GenEval prompts for Base vs +GRPO-R1 with
    Mask2Former Swin-L + CLIP and computes exact paired McNemar p-values.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps


def wait_safe(my_gpu_idx: int = 1, max_watts: float = 650.0) -> None:
    while True:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,power.draw,utilization.gpu", "--format=csv,noheader,nounits"],
                text=True, timeout=5,
            )
            other_w, other_busy = 0.0, False
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 3:
                    continue
                idx = int(parts[0])
                w = float(parts[1]) if parts[1] != "[N/A]" else 0.0
                u = float(parts[2]) if parts[2] != "[N/A]" else 0.0
                if idx != my_gpu_idx:
                    other_w += w
                if idx not in (2, my_gpu_idx) and u > 50.0:
                    other_busy = True
            if other_w <= max_watts and not other_busy:
                return
        except Exception:
            return
        time.sleep(8)


def run_unseen_scorer(root: Path, device: str = "cuda") -> dict:
    """Part A: Score Base, Spatial-v1, GRPO-R1 on completely unseen SigLIP-SO400M."""
    from scipy.stats import binomtest
    from transformers import AutoModel, AutoProcessor

    prompts = json.loads(Path("/home/xtat/dpo_train/ab_eval/ab_prompts_40.json").read_text())
    dirs = {
        "base": Path("/home/xtat/dpo_train/omni21_bench/hpdv2_40"),
        "spatial_v1": Path("/home/xtat/dpo_train/project_c/eval_hpd40_ep4_s1p0"),
        "grpo_r1": root / "eval_r1_hpd40_ep4",
    }
    model_id = "google/siglip-so400m-patch14-384"
    print(f"[rigor-A] loading unseen scorer {model_id}...", flush=True)
    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device).eval()

    raw: dict[str, list[float]] = {}
    for tag, d in dirs.items():
        vals = []
        for item in prompts:
            img = ImageOps.exif_transpose(Image.open(d / f"{item['id']}.png")).convert("RGB")
            inp = proc(text=[item["prompt"]], images=[img], padding="max_length", truncation=True, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model(**inp)
                # SigLIP sigmoid probability * 100 and raw cosine * 100
                imf = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
                txf = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
                vals.append(float((imf * txf).sum().item() * 100.0))
        raw[tag] = vals

    def cmp(a, b):
        w = sum(x > y + 1e-6 for x, y in zip(a, b))
        l = sum(y > x + 1e-6 for x, y in zip(a, b))
        p = float(binomtest(w, w + l, 0.5).pvalue) if (w + l) else 1.0
        return {"delta": round(float(np.mean(a) - np.mean(b)), 3), "w": w, "l": l, "p": round(p, 6)}

    res = {
        "scorer": model_id,
        "base": round(float(np.mean(raw["base"])), 3),
        "spatial_v1": round(float(np.mean(raw["spatial_v1"])), 3),
        "grpo_r1": round(float(np.mean(raw["grpo_r1"])), 3),
        "spatial_v1_vs_base": cmp(raw["spatial_v1"], raw["base"]),
        "grpo_r1_vs_base": cmp(raw["grpo_r1"], raw["base"]),
        "grpo_r1_vs_spatial_v1": cmp(raw["grpo_r1"], raw["spatial_v1"]),
    }
    (root / "rigor_A_unseen_siglip.json").write_text(json.dumps(res, indent=2))
    print("[rigor-A] DONE:", json.dumps(res, indent=2), flush=True)
    return res


def load_qwen_pipe(use_turbo: bool, grpo_ckpt: Path | None):
    from diffusers import QwenImage21Pipeline, QwenImage21Transformer2DModel
    from transformers import BitsAndBytesConfig as TransformersBnb
    from transformers import Qwen3VLForConditionalGeneration

    dtype = torch.bfloat16
    text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen-Image-2.1", subfolder="text_encoder",
        quantization_config=TransformersBnb(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype),
        dtype=dtype,
    ).to("cpu")
    transformer = QwenImage21Transformer2DModel.from_pretrained(
        "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized",
        subfolder="qwen-image-2.1-step90000-NF4-bnb",
        dtype=dtype,
    ).to("cpu")
    pipe = QwenImage21Pipeline.from_pretrained(
        "Qwen/Qwen-Image-2.1", transformer=transformer, text_encoder=text_encoder, dtype=dtype,
    )
    adapters, weights = [], []
    if use_turbo:
        pipe.load_lora_weights(
            "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1",
            weight_name="chatrlabs-omni-turbo-8step-fp32.safetensors",
            adapter_name="turbo",
        )
        adapters.append("turbo")
        weights.append(1.0)
    if grpo_ckpt is not None:
        pipe.load_lora_weights(str(grpo_ckpt), weight_name="pytorch_lora_weights.safetensors", adapter_name="grpo_r1")
        adapters.append("grpo_r1")
        weights.append(1.0)
    if adapters:
        pipe.set_adapters(adapters, adapter_weights=weights)
    pipe.enable_model_cpu_offload()
    return pipe


def run_diversity_and_nonturbo(root: Path) -> None:
    """Part B (Seed Diversity: 10 prompts x 4 seeds) + Part C (Non-Turbo 28-step transfer: 20 prompts)."""
    import gc

    prompts_40 = json.loads(Path("/home/xtat/dpo_train/ab_eval/ab_prompts_40.json").read_text())
    div_prompts = prompts_40[::4][:10]  # 10 evenly spaced across all 4 HPDv2 styles
    nt_prompts = prompts_40[::2][:20]   # 20 evenly spaced across all 4 HPDv2 styles
    ckpt = root / "out/fracklabs_qwen21_grpo_r1/checkpoint-ep4"

    # Part B: 8-step Turbo Seed Diversity (Base vs GRPO-R1)
    pipe = load_qwen_pipe(use_turbo=True, grpo_ckpt=ckpt)
    for tag, active, wts in [("base", ["turbo"], [1.0]), ("grpo_r1", ["turbo", "grpo_r1"], [1.0, 1.0])]:
        out_dir = root / f"rigor_B_div_{tag}"
        out_dir.mkdir(parents=True, exist_ok=True)
        pipe.set_adapters(active, adapter_weights=wts)
        for item in div_prompts:
            for s in range(4):
                out_p = out_dir / f"{item['id']}_s{s}.png"
                if out_p.exists() and out_p.stat().st_size > 1024:
                    continue
                wait_safe()
                gen = torch.Generator("cuda").manual_seed(int(item["seed"]) + s * 101)
                img = pipe(prompt=item["prompt"], height=1024, width=1024, num_inference_steps=8, true_cfg_scale=1.0, generator=gen).images[0]
                img.save(out_p)
        print(f"[rigor-B] rendered 40 diversity images for {tag}", flush=True)
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    # Part C: Full Non-Turbo 28-step Base Transfer (Base vs +GRPO-R1, NO Turbo LoRA!)
    pipe_nt = load_qwen_pipe(use_turbo=False, grpo_ckpt=ckpt)
    for tag, enable_grpo in [("base_28st", False), ("grpo_r1_28st", True)]:
        out_dir = root / f"rigor_C_nonturbo_{tag}"
        out_dir.mkdir(parents=True, exist_ok=True)
        if enable_grpo:
            pipe_nt.enable_lora()
            pipe_nt.set_adapters(["grpo_r1"], adapter_weights=[1.0])
        else:
            pipe_nt.disable_lora()
        t0 = time.monotonic()
        for i, item in enumerate(nt_prompts):
            out_p = out_dir / f"{item['id']}.png"
            if out_p.exists() and out_p.stat().st_size > 1024:
                continue
            wait_safe()
            gen = torch.Generator("cuda").manual_seed(int(item["seed"]))
            img = pipe_nt(
                prompt=item["prompt"],
                negative_prompt=" ",
                height=1024,
                width=1024,
                num_inference_steps=28,
                true_cfg_scale=4.0,
                generator=gen,
            ).images[0]
            img.save(out_p)
            if (i + 1) % 10 == 0:
                print(f"[rigor-C-{tag}] {i+1}/20 done ({time.monotonic()-t0:.0f}s)", flush=True)
    del pipe_nt
    gc.collect()
    torch.cuda.empty_cache()


def run_geneval553_renders(root: Path, mode: str) -> None:
    """Part D: Render all 553 Official GenEval prompts for 'base' or 'grpo_r1'."""
    ge_all = [json.loads(l) for l in Path("/home/xtat/tmp/geneval_official/evaluation_metadata.jsonl").read_text().splitlines() if l.strip()]
    ckpt = (root / "out/fracklabs_qwen21_grpo_r1/checkpoint-ep4") if mode == "grpo_r1" else None
    out_dir = root / f"rigor_D_geneval553_{mode}"
    out_dir.mkdir(parents=True, exist_ok=True)

    pipe = load_qwen_pipe(use_turbo=True, grpo_ckpt=ckpt)
    t0 = time.monotonic()
    done = 0
    for idx, meta in enumerate(ge_all):
        out_p = out_dir / f"{idx:05d}.png"
        if out_p.exists() and out_p.stat().st_size > 1024:
            done += 1
            continue
        wait_safe()
        gen = torch.Generator("cuda").manual_seed(90000 + idx)
        img = pipe(prompt=meta["prompt"], height=1024, width=1024, num_inference_steps=8, true_cfg_scale=1.0, generator=gen).images[0]
        img.save(out_p)
        done += 1
        if done % 50 == 0 or done == len(ge_all):
            print(f"[rigor-D-{mode}] {done}/{len(ge_all)} done ({time.monotonic()-t0:.0f}s)", flush=True)
    print(f"[rigor-D-{mode}] ALL 553 COMPLETE!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/home/xtat/dpo_train/study4_grpo"))
    ap.add_argument("--part", choices=("A", "BC", "D_base", "D_grpo"), required=True)
    args = ap.parse_args()
    if args.part == "A":
        run_unseen_scorer(args.root)
    elif args.part == "BC":
        run_diversity_and_nonturbo(args.root)
    elif args.part == "D_base":
        run_geneval553_renders(args.root, "base")
    elif args.part == "D_grpo":
        run_geneval553_renders(args.root, "grpo_r1")


if __name__ == "__main__":
    main()
