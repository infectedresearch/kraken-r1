#!/usr/bin/env python3
"""Study #5 (Kraken R1 Stage 3) Rigor Suite — Unseen SigLIP-SO400M + Full Official GenEval-553 + McNemar.

Runs sequentially on a single GPU (strictly power-guarded via wait_safe):
  1. Part A: Scores Base, Spatial-v1, GRPO-R1, and EditRemove-v1 (ep2) on unseen
     google/siglip-so400m-patch14-384 (HPDv2-40) with exact binomial p-values.
  2. Part D: Renders all 553 Official GenEval prompts for EditRemove-v1 (ep2)
     (exact same seeds 90000+idx, 8-step Turbo, resumable).
  3. Part D-score: Scores with Official Mask2Former Swin-L + CLIP and computes
     exact paired McNemar's test vs Base AND vs GRPO-R1.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps


def exact_binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial p-value for p=0.5 (identical to scipy.stats.binomtest)."""
    if n <= 0:
        return 1.0
    m = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(m + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def wait_safe(my_gpu_idx: int = 0, max_watts: float = 650.0) -> None:
    while True:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,power.draw,utilization.gpu", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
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


def run_unseen_siglip(s5_root: Path, s4_root: Path, device: str = "cuda") -> dict:
    from transformers import AutoModel, AutoProcessor

    prompts = json.loads(Path("/home/xtat/dpo_train/ab_eval/ab_prompts_40.json").read_text())
    dirs = {
        "base": Path("/home/xtat/dpo_train/omni21_bench/hpdv2_40"),
        "spatial_v1": Path("/home/xtat/dpo_train/project_c/eval_hpd40_ep4_s1p0"),
        "grpo_r1": s4_root / "eval_r1_hpd40_ep4",
        "editremove_ep2": s5_root / "eval_hpd40_ep2",
    }
    model_id = "google/siglip-so400m-patch14-384"
    print(f"[s5-rigor-A] loading unseen scorer {model_id}...", flush=True)
    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device).eval()

    raw: dict[str, list[float]] = {}
    for tag, d in dirs.items():
        vals = []
        for item in prompts:
            img = ImageOps.exif_transpose(Image.open(d / f"{item['id']}.png")).convert("RGB")
            inp = proc(
                text=[item["prompt"]],
                images=[img],
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                out = model(**inp)
                imf = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
                txf = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
                vals.append(float((imf * txf).sum().item() * 100.0))
        raw[tag] = vals

    def cmp(a: list[float], b: list[float]) -> dict:
        w = sum(x > y + 1e-6 for x, y in zip(a, b))
        l = sum(y > x + 1e-6 for x, y in zip(a, b))
        p = exact_binom_two_sided(w, w + l)
        return {"delta": round(float(np.mean(a) - np.mean(b)), 3), "w": w, "l": l, "p": round(p, 6)}

    res = {
        "scorer": model_id,
        "base": round(float(np.mean(raw["base"])), 3),
        "spatial_v1": round(float(np.mean(raw["spatial_v1"])), 3),
        "grpo_r1": round(float(np.mean(raw["grpo_r1"])), 3),
        "editremove_ep2": round(float(np.mean(raw["editremove_ep2"])), 3),
        "editremove_vs_base": cmp(raw["editremove_ep2"], raw["base"]),
        "editremove_vs_spatial_v1": cmp(raw["editremove_ep2"], raw["spatial_v1"]),
        "editremove_vs_grpo_r1": cmp(raw["editremove_ep2"], raw["grpo_r1"]),
    }
    (s5_root / "rigor_A_unseen_siglip_s5.json").write_text(json.dumps(res, indent=2))
    print("[s5-rigor-A] DONE:\n" + json.dumps(res, indent=2), flush=True)
    del model, proc
    gc.collect()
    torch.cuda.empty_cache()
    return res


def load_qwen_pipe(ckpt: Path):
    from diffusers import QwenImage21Pipeline, QwenImage21Transformer2DModel
    from transformers import BitsAndBytesConfig as TransformersBnb
    from transformers import Qwen3VLForConditionalGeneration

    dtype = torch.bfloat16
    text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen-Image-2.1",
        subfolder="text_encoder",
        quantization_config=TransformersBnb(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
        ),
        dtype=dtype,
    ).to("cpu")
    transformer = QwenImage21Transformer2DModel.from_pretrained(
        "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized",
        subfolder="qwen-image-2.1-step90000-NF4-bnb",
        dtype=dtype,
    ).to("cpu")
    pipe = QwenImage21Pipeline.from_pretrained(
        "Qwen/Qwen-Image-2.1",
        transformer=transformer,
        text_encoder=text_encoder,
        dtype=dtype,
    )
    pipe.load_lora_weights(
        "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1",
        weight_name="chatrlabs-omni-turbo-8step-fp32.safetensors",
        adapter_name="turbo",
    )
    pipe.load_lora_weights(str(ckpt), weight_name="pytorch_lora_weights.safetensors", adapter_name="editremove")
    pipe.set_adapters(["turbo", "editremove"], adapter_weights=[1.0, 1.0])
    pipe.enable_model_cpu_offload()
    return pipe


def run_geneval553_renders(s5_root: Path, my_gpu_idx: int) -> Path:
    ge_all = [
        json.loads(l)
        for l in Path("/home/xtat/tmp/geneval_official/evaluation_metadata.jsonl").read_text().splitlines()
        if l.strip()
    ]
    ckpt = s5_root / "out/fracklabs_qwen21_editremove_v1/checkpoint-ep2"
    out_dir = s5_root / "rigor_D_geneval553_editremove_ep2"
    out_dir.mkdir(parents=True, exist_ok=True)

    existing = sum(1 for i in range(len(ge_all)) if (out_dir / f"{i:05d}.png").exists() and (out_dir / f"{i:05d}.png").stat().st_size > 1024)
    print(f"[s5-rigor-D] starting GenEval-553 renders ({existing}/{len(ge_all)} already present)", flush=True)
    if existing < len(ge_all):
        pipe = load_qwen_pipe(ckpt)
        t0 = time.monotonic()
        done = 0
        for idx, meta in enumerate(ge_all):
            out_p = out_dir / f"{idx:05d}.png"
            if out_p.exists() and out_p.stat().st_size > 1024:
                done += 1
                continue
            wait_safe(my_gpu_idx=my_gpu_idx)
            gen = torch.Generator("cuda").manual_seed(90000 + idx)
            img = pipe(
                prompt=meta["prompt"],
                height=1024,
                width=1024,
                num_inference_steps=8,
                true_cfg_scale=1.0,
                generator=gen,
            ).images[0]
            img.save(out_p)
            done += 1
            if done % 25 == 0 or done == len(ge_all):
                elapsed = time.monotonic() - t0
                print(f"[s5-rigor-D] {done}/{len(ge_all)} done ({elapsed:.0f}s)", flush=True)
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
    print("[s5-rigor-D] ALL 553 RENDERS COMPLETE!", flush=True)
    return out_dir


def score_and_mcnemar(s5_root: Path, s4_root: Path, render_dir: Path) -> dict:
    scored_dir = s5_root / "geneval553_scored_editremove_ep2"
    imgs_dir = scored_dir / "images"
    imgs_dir.mkdir(parents=True, exist_ok=True)
    meta_path = Path("/home/xtat/tmp/geneval_official/evaluation_metadata.jsonl")
    n_prompts = sum(1 for l in meta_path.read_text().splitlines() if l.strip())

    for idx in range(n_prompts):
        d = imgs_dir / f"{idx:05d}"
        d.mkdir(exist_ok=True)
        link = d / "0000.png"
        target = render_dir / f"{idx:05d}.png"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(target)

    out_jsonl = scored_dir / "results.jsonl"
    out_summary = scored_dir / "summary.json"
    print("[s5-rigor-D] running official Mask2Former Swin-L GenEval-553 scorer...", flush=True)
    subprocess.run(
        [
            sys.executable,
            "/home/xtat/tmp/geneval_official/score_geneval_official.py",
            "--meta",
            str(meta_path),
            "--images-dir",
            str(imgs_dir),
            "--out-jsonl",
            str(out_jsonl),
            "--out-summary",
            str(out_summary),
            "--device",
            "cuda",
        ],
        check=True,
    )

    def load_res(p: Path) -> list[dict]:
        return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]

    base_r = load_res(s4_root / "geneval553_scored_base/results.jsonl")
    grpo_r = load_res(s4_root / "geneval553_scored_grpo_r1/results.jsonl")
    s5_r = load_res(out_jsonl)

    def mcnemar_block(cand: list[dict], ref: list[dict], ref_name: str) -> dict:
        def calc(pairs):
            n = len(pairs)
            ref_ok = sum(1 for c, r in pairs if r["correct"])
            c_ok = sum(1 for c, r in pairs if c["correct"])
            f2p = sum(1 for c, r in pairs if (not r["correct"]) and c["correct"])
            p2f = sum(1 for c, r in pairs if r["correct"] and (not c["correct"]))
            p = exact_binom_two_sided(f2p, f2p + p2f)
            return {
                "n": n,
                f"{ref_name}_pct": round(100.0 * ref_ok / n, 2),
                "editremove_pct": round(100.0 * c_ok / n, 2),
                "delta_pct": round(100.0 * (c_ok - ref_ok) / n, 2),
                "flips_fail_to_pass": f2p,
                "flips_pass_to_fail": p2f,
                "mcnemar_exact_p": round(p, 6),
            }

        by_tag_pairs = defaultdict(list)
        all_pairs = list(zip(cand, ref))
        for c, r in all_pairs:
            by_tag_pairs[c["tag"]].append((c, r))
        by_tag = {t: calc(by_tag_pairs[t]) for t in sorted(by_tag_pairs)}
        cat_avg_ref = round(float(np.mean([v[f"{ref_name}_pct"] for v in by_tag.values()])), 2)
        cat_avg_cand = round(float(np.mean([v["editremove_pct"] for v in by_tag.values()])), 2)
        overall = calc(all_pairs)
        overall[f"{ref_name}_cat_avg_pct"] = cat_avg_ref
        overall["editremove_cat_avg_pct"] = cat_avg_cand
        overall["cat_avg_delta_pct"] = round(cat_avg_cand - cat_avg_ref, 2)
        return {"overall": overall, "by_tag": by_tag}

    mcn = {
        "vs_base": mcnemar_block(s5_r, base_r, "base"),
        "vs_grpo_r1": mcnemar_block(s5_r, grpo_r, "grpo_r1"),
    }
    (s5_root / "rigor_D_geneval553_mcnemar_s5.json").write_text(json.dumps(mcn, indent=2))
    print("[s5-rigor-D] McNEMAR COMPLETE:\n" + json.dumps(mcn, indent=2), flush=True)
    return mcn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--s5-root", type=Path, default=Path("/home/xtat/dpo_train/study5_remove"))
    ap.add_argument("--s4-root", type=Path, default=Path("/home/xtat/dpo_train/study4_grpo"))
    ap.add_argument("--gpu-idx", type=int, default=0)
    ap.add_argument("--skip-siglip", action="store_true")
    args = ap.parse_args()

    if not args.skip_siglip:
        run_unseen_siglip(args.s5_root, args.s4_root)
    render_dir = run_geneval553_renders(args.s5_root, args.gpu_idx)
    score_and_mcnemar(args.s5_root, args.s4_root, render_dir)


if __name__ == "__main__":
    main()
