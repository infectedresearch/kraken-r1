#!/usr/bin/env python3
"""Study #4 Stage 2: Programmatic Multi-Objective GRPO Reward & Group-Advantage Pair Builder.

Scores all 1,200 on-policy Qwen-2.1 rollouts (300 prompts x 4 seeds):
  - Compositional track (100 prompts = 400 imgs): Mask2Former Swin-L + CLIP + PickScore + HPSv2.1
  - Aesthetic + Complex tracks (200 prompts = 800 imgs): HPSv2.1 + PickScore v1 + CLIP ViT-L/14

Computes group-relative GRPO reward within each 4-seed group and emits high-advantage
on-policy (best, worst) preference pairs with normalized advantage_weight in [0.5, 2.0].
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoModel, AutoProcessor, CLIPModel, CLIPProcessor

GENEVAL_DIR = Path("/home/xtat/tmp/geneval_official")
if str(GENEVAL_DIR) not in sys.path:
    sys.path.insert(0, str(GENEVAL_DIR))


def run_mask2former_and_clip_pick(root: Path, prompts: list[dict], device: str = "cuda") -> dict:
    from score_geneval_official import GenEvalScorer

    roll_dir = root / "r1_rollouts"
    scorer = GenEvalScorer(device=device)
    ps_proc = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
    ps_model = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1").to(device).eval()

    out: dict[str, dict] = {}
    t0 = time.monotonic()
    for idx, item in enumerate(prompts):
        pid = item["id"]
        prompt = item["prompt"]
        meta = item.get("geneval_meta")
        group = {}
        for k in range(4):
            p = roll_dir / f"{pid}_s{k}.png"
            if not p.exists():
                continue
            img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            # CLIP ViT-L/14
            inp = scorer.clip_proc(
                text=[prompt], images=[img], return_tensors="pt", padding=True, truncation=True
            ).to(device)
            with torch.no_grad():
                co = scorer.clip_model(**inp)
                imf = co.image_embeds / co.image_embeds.norm(dim=-1, keepdim=True)
                txf = co.text_embeds / co.text_embeds.norm(dim=-1, keepdim=True)
                clip_v = float((imf * txf).sum().item() * 100.0)
            # PickScore v1
            pinp = ps_proc(
                images=[img], text=[prompt], padding=True, truncation=True, max_length=77, return_tensors="pt"
            ).to(device)
            with torch.no_grad():
                pick_v = float(ps_model(**pinp).logits_per_image.item())
            # Mask2Former programmatic check on compositional track
            ge_ok = None
            if meta is not None:
                ge_ok = bool(scorer.evaluate_image(p, meta)["correct"])
            group[f"s{k}"] = {
                "path": str(p),
                "clip": round(clip_v, 4),
                "pickscore": round(pick_v, 4),
                "geneval_pass": ge_ok,
            }
        out[pid] = group
        if (idx + 1) % 50 == 0 or (idx + 1) == len(prompts):
            print(f"[s4-score-cp] {idx+1}/{len(prompts)} prompts ({time.monotonic()-t0:.1f}s)", flush=True)
    return out


def build_grpo_pairs(root: Path, prompts: list[dict], cp: dict, hps: dict) -> tuple[list[dict], dict]:
    # Global z-score stats per metric across all 1,200 rollouts
    all_hps, all_pick, all_clip = [], [], []
    for item in prompts:
        pid = item["id"]
        for k in range(4):
            sk = f"s{k}"
            if sk in cp.get(pid, {}) and sk in hps.get(pid, {}):
                all_hps.append(hps[pid][sk])
                all_pick.append(cp[pid][sk]["pickscore"])
                all_clip.append(cp[pid][sk]["clip"])

    mu_h, sd_h = float(np.mean(all_hps)), float(np.std(all_hps) + 1e-6)
    mu_p, sd_p = float(np.mean(all_pick)), float(np.std(all_pick) + 1e-6)
    mu_c, sd_c = float(np.mean(all_clip)), float(np.std(all_clip) + 1e-6)

    pairs = []
    stats = {
        "total_prompts": len(prompts),
        "total_rollouts_scored": len(all_hps),
        "mean_hps": round(mu_h, 3),
        "mean_pickscore": round(mu_p, 3),
        "mean_clip": round(mu_c, 3),
        "compositional_pass_rate": 0.0,
        "compositional_any_pass_rate": 0.0,
        "kept_pairs": 0,
        "by_track": {},
    }

    comp_total = comp_pass = comp_any = 0
    raw_gaps = []

    for item in prompts:
        pid = item["id"]
        track = item["track"]
        subtask = item["subtask"]
        tb = stats["by_track"].setdefault(track, {"prompts": 0, "kept": 0})
        tb["prompts"] += 1

        cands = []
        for k in range(4):
            sk = f"s{k}"
            if sk not in cp.get(pid, {}) or sk not in hps.get(pid, {}):
                continue
            hv = float(hps[pid][sk])
            pv = float(cp[pid][sk]["pickscore"])
            cv = float(cp[pid][sk]["clip"])
            ge_ok = cp[pid][sk]["geneval_pass"]
            zh = (hv - mu_h) / sd_h
            zp = (pv - mu_p) / sd_p
            zc = (cv - mu_c) / sd_c
            if track == "compositional":
                r = 3.0 * (1.0 if ge_ok else 0.0) + 0.35 * zh + 0.35 * zp + 0.30 * zc
            else:
                r = 0.40 * zh + 0.35 * zp + 0.25 * zc
            cands.append({
                "sk": sk,
                "path": cp[pid][sk]["path"],
                "reward": r,
                "hps": hv,
                "pick": pv,
                "clip": cv,
                "ge_ok": ge_ok,
            })

        if len(cands) < 2:
            continue

        if track == "compositional":
            comp_total += len(cands)
            n_ok = sum(1 for c in cands if c["ge_ok"])
            comp_pass += n_ok
            comp_any += int(n_ok > 0)

        cands.sort(key=lambda x: x["reward"], reverse=True)
        best, worst = cands[0], cands[-1]
        gap = best["reward"] - worst["reward"]
        dh = best["hps"] - worst["hps"]
        dp = best["pick"] - worst["pick"]
        dc = best["clip"] - worst["clip"]

        keep = False
        if track == "compositional":
            # Gold on-policy spatial signal: best passes & worst fails, OR strong multi-metric gap
            if best["ge_ok"] and not worst["ge_ok"]:
                keep = True
            elif best["ge_ok"] and gap >= 0.8 and dc >= -0.5:
                keep = True
        else:
            # Within-group raw margins (avoid cross-prompt std dilution!)
            wins = int(dh >= 0.35) + int(dp >= 0.15) + int(dc >= 0.20)
            strong_margin = (dh >= 0.70 and dp >= 0.05) or (dp >= 0.40 and dh >= 0.10) or (wins >= 2 and (dh + dp + 0.5 * dc) >= 0.90)
            if strong_margin and dc >= -0.50:
                keep = True

        if keep:
            raw_gaps.append(gap)
            tb["kept"] += 1
            pairs.append({
                "id": pid,
                "track": track,
                "task": subtask,
                "source": subtask,
                "prompt": item["prompt"],
                "winner_path": best["path"],
                "loser_path": worst["path"],
                "reward_gap": round(gap, 4),
                "hps_margin": round(dh, 3),
                "pick_margin": round(dp, 3),
                "clip_margin": round(dc, 3),
                "winner_ge_pass": best["ge_ok"],
                "loser_ge_pass": worst["ge_ok"],
            })

    # Normalize GRPO advantage weights into [0.6, 1.8] with mean ~ 1.0
    if raw_gaps:
        med = float(np.median(raw_gaps)) + 1e-6
        for row in pairs:
            w = float(np.clip(row["reward_gap"] / med, 0.6, 1.8))
            row["advantage_weight"] = round(w, 3)

    stats["kept_pairs"] = len(pairs)
    if comp_total > 0:
        stats["compositional_pass_rate"] = round(100.0 * comp_pass / comp_total, 2)
        stats["compositional_any_pass_rate"] = round(100.0 * comp_any / max(1, stats["by_track"].get("compositional", {}).get("prompts", 1)), 2)
    return pairs, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/home/xtat/dpo_train/study4_grpo"))
    ap.add_argument("--stage", choices=("cp", "build"), required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    prompts = json.loads((args.root / "prompts_300.json").read_text())
    if args.stage == "cp":
        cp = run_mask2former_and_clip_pick(args.root, prompts, device=args.device)
        (args.root / "r1_scores_cp.json").write_text(json.dumps(cp, indent=2))
        print(f"[s4-score-cp] Saved {len(cp)} prompt groups -> r1_scores_cp.json", flush=True)
    else:
        cp = json.loads((args.root / "r1_scores_cp.json").read_text())
        hps = json.loads((args.root / "r1_scores_hps.json").read_text())
        pairs, stats = build_grpo_pairs(args.root, prompts, cp, hps)
        (args.root / "r1_pairs_grpo.json").write_text(json.dumps(pairs, indent=2))
        (args.root / "r1_summary.json").write_text(json.dumps(stats, indent=2))
        print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
