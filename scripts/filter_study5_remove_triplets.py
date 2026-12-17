#!/usr/bin/env python3
"""Study #5 Stage 2: Programmatic Mask2Former + CLIP Verifier for Reverse-Addition Subject-Remove Triplets.

For each (B=clean_original, A=with_added_object, S=student_removal_attempt):
  - Verifies B has 0 detections of target_coco_class (artifact-free Winner!)
  - Verifies A has >=1 detection of target_coco_class (valid edit input!)
  - Verifies CLIP-Img(A, B) >= 0.80 (background preserved)
  - Classifies S:
      Tier 1 (gold_fail_to_remove): S still has >=1 detection of target_coco_class
      Tier 2 (refinement): S has 0 detections, but MAE(S, B) >= 8.0/255 (B is cleaner ground truth)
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

GENEVAL_DIR = Path("/home/xtat/tmp/geneval_official")
if str(GENEVAL_DIR) not in sys.path:
    sys.path.insert(0, str(GENEVAL_DIR))

from score_geneval_official import GenEvalScorer  # noqa: E402


def clip_img_sim(scorer: GenEvalScorer, im1: Image.Image, im2: Image.Image) -> float:
    inp = scorer.clip_proc(images=[im1, im2], return_tensors="pt").to(scorer.device)
    with torch.no_grad():
        f = scorer.clip_model.get_image_features(**inp)
        if not isinstance(f, torch.Tensor):
            f = f.pooler_output
        f = f / f.norm(dim=-1, keepdim=True)
        return float((f[0] * f[1]).sum().item())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/home/xtat/dpo_train/study5_remove"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    items = json.loads((args.root / "prompts_120.json").read_text())
    scorer = GenEvalScorer(device=args.device)

    kept = []
    stats = {
        "total": 0,
        "valid_B_zero": 0,
        "valid_A_present": 0,
        "valid_bg_preserved": 0,
        "student_failed_to_remove": 0,
        "kept_tier1": 0,
        "kept_tier2": 0,
        "kept_total": 0,
    }

    t0 = time.monotonic()
    for idx, item in enumerate(items):
        pid = item["id"]
        cls = item["target_coco_class"]
        pB = args.root / "clean_B" / f"{pid}.png"
        pA = args.root / "with_obj_A" / f"{pid}.png"
        pS = args.root / "student_rem_S" / f"{pid}.png"
        if not (pB.exists() and pA.exists() and pS.exists()):
            continue

        imB = ImageOps.exif_transpose(Image.open(pB)).convert("RGB")
        imA = ImageOps.exif_transpose(Image.open(pA)).convert("RGB")
        imS = ImageOps.exif_transpose(Image.open(pS)).convert("RGB")

        detB = scorer.detect(imB, "single_object")
        detA = scorer.detect(imA, "single_object")
        detS = scorer.detect(imS, "single_object")

        cB = len(detB.get(cls, []))
        cA = len(detA.get(cls, []))
        cS = len(detS.get(cls, []))
        bg_sim = clip_img_sim(scorer, imA, imB)
        mae_sb = float(np.mean(np.abs(np.asarray(imS, dtype=np.float32) - np.asarray(imB, dtype=np.float32))))

        stats["total"] += 1
        stats["valid_B_zero"] += int(cB == 0)
        stats["valid_A_present"] += int(cA >= 1)
        stats["valid_bg_preserved"] += int(bg_sim >= 0.80)

        if cB == 0 and cA >= 1 and bg_sim >= 0.80:
            tier = None
            adv_w = 1.0
            if cS >= 1:
                stats["student_failed_to_remove"] += 1
                stats["kept_tier1"] += 1
                tier = "tier1_gold_fail_to_remove"
                adv_w = 1.5
            elif mae_sb >= 8.0:
                stats["kept_tier2"] += 1
                tier = "tier2_cleaner_gt"
                adv_w = 0.8
            if tier is not None:
                kept.append({
                    "id": pid,
                    "task": "subject_remove",
                    "tier": tier,
                    "prompt": item["remove_prompt"],
                    "cond_path": str(pA),
                    "winner_path": str(pB),
                    "loser_path": str(pS),
                    "target_coco_class": cls,
                    "bg_clip_sim": round(bg_sim, 4),
                    "mae_student_vs_gt": round(mae_sb, 2),
                    "advantage_weight": adv_w,
                })

        if (idx + 1) % 30 == 0 or (idx + 1) == len(items):
            print(f"[s5-filter] {idx+1}/{len(items)} ({time.monotonic()-t0:.1f}s) | kept={len(kept)} (t1={stats['kept_tier1']}, t2={stats['kept_tier2']})", flush=True)

    stats["kept_total"] = len(kept)
    (args.root / "pairs_remove_verified.json").write_text(json.dumps(kept, indent=2))
    (args.root / "filter_summary.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
