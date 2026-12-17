#!/usr/bin/env python3
"""FrackLabs Project C: Flow-Matching Diffusion-DPO + SFT QLoRA trainer for Qwen-Image-2.1.

Trains a PEFT QLoRA adapter on the NF4 QwenImage21Transformer2DModel using
programmatically verified (Mask2Former Swin-L) spatial preference pairs.
The resulting LoRA stacks directly alongside the 8-step Turbo LoRA via
`pipe.set_adapters(["turbo", "spatial"], adapter_weights=[1.0, scale])`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict
from diffusers import QwenImage21Pipeline, QwenImage21Transformer2DModel
from transformers import BitsAndBytesConfig as TransformersBnb
from transformers import Qwen3VLForConditionalGeneration


def wait_safe(my_gpu_idx: int = 1, max_watts: float = 650.0) -> None:
    if max_watts <= 0:
        return
    while True:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,power.draw,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
            )
            other_w = 0.0
            other_busy = False
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 3:
                    continue
                idx = int(parts[0])
                w = float(parts[1]) if parts[1] != "[N/A]" else 0.0
                u = float(parts[2]) if parts[2] != "[N/A]" else 0.0
                if idx != my_gpu_idx:
                    other_w += w
                # GPU 2 runs continuous magenta-rt; pause if any other non-self GPU is heavily active
                if idx not in (2, my_gpu_idx) and u > 50.0:
                    other_busy = True
            if other_w <= max_watts and not other_busy:
                return
        except Exception:
            return
        time.sleep(8)


def load_rgba_tensor(path: Path, resolution: int, image_processor) -> torch.Tensor:
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGBA")
    return image_processor.preprocess(img, width=resolution, height=resolution).unsqueeze(2)


@torch.no_grad()
def pre_encode_dataset(
    pairs: list[dict],
    cache_path: Path,
    base_model_id: str,
    resolution: int,
    device: torch.device,
) -> list[dict]:
    if cache_path.exists():
        print(f"[cache] loading pre-encoded pairs from {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    dtype = torch.bfloat16
    print(f"[cache] loading Qwen3-VL text encoder + VAE from {base_model_id}...", flush=True)
    text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        base_model_id,
        subfolder="text_encoder",
        quantization_config=TransformersBnb(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
        ),
        torch_dtype=dtype,
    ).to(device)
    pipe = QwenImage21Pipeline.from_pretrained(
        base_model_id,
        transformer=None,
        text_encoder=text_encoder,
        torch_dtype=dtype,
    )
    pipe.vae.to(device=device, dtype=dtype)
    pipe.vae.eval()

    lat_h = resolution // pipe.vae_scale_factor
    lat_w = resolution // pipe.vae_scale_factor
    img_shapes = [[(1, lat_h, lat_w)]]

    encoded = []
    t0 = time.monotonic()
    for idx, p in enumerate(pairs):
        prompt = p["prompt"]
        # Encode prompt via exact pipeline method
        pe, pe_mask, img_pad_mask = pipe.encode_prompt(prompt=prompt, image=None, device=device)

        # Encode winner and loser images via exact pipeline RGBA VAE normalization + packing
        w_img = load_rgba_tensor(Path(p["winner_path"]), resolution, pipe.image_processor).to(device=device, dtype=dtype)
        l_img = load_rgba_tensor(Path(p["loser_path"]), resolution, pipe.image_processor).to(device=device, dtype=dtype)

        gen = torch.Generator(device=device).manual_seed(0)
        z_w = pipe._encode_vae_image(w_img, generator=gen)[:, :, 0]  # (1, C, H, W)
        z_l = pipe._encode_vae_image(l_img, generator=gen)[:, :, 0]

        z_w = pipe._pack_latents(z_w, 1, z_w.shape[1], z_w.shape[2], z_w.shape[3])  # (1, H*W, C)
        z_l = pipe._pack_latents(z_l, 1, z_l.shape[1], z_l.shape[2], z_l.shape[3])

        # Append 1 slot per 2x2 group of target latents (exact pipeline convention)
        full_img_mask = torch.cat(
            [img_pad_mask, img_pad_mask.new_ones(img_pad_mask.shape[0], z_w.shape[1] // 4)],
            dim=1,
        )

        encoded.append(
            {
                "id": p["id"],
                "task": p.get("task", "unknown"),
                "tier": p.get("tier", "unknown"),
                "prompt": prompt,
                "prompt_embeds": pe.to("cpu", dtype=torch.bfloat16),
                "prompt_embeds_mask": pe_mask.to("cpu") if pe_mask is not None else None,
                "img_mask": full_img_mask.to("cpu"),
                "img_shapes": img_shapes,
                "z_w": z_w.to("cpu", dtype=torch.bfloat16),
                "z_l": z_l.to("cpu", dtype=torch.bfloat16),
                "advantage_weight": float(p.get("advantage_weight", 1.0)),
            }
        )
        if (idx + 1) % 20 == 0 or (idx + 1) == len(pairs):
            print(f"[cache] encoded {idx+1}/{len(pairs)} pairs ({time.monotonic()-t0:.1f}s)", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(encoded, cache_path)
    print(f"[cache] saved {len(encoded)} encoded pairs to {cache_path}", flush=True)

    del pipe, text_encoder
    gc.collect()
    torch.cuda.empty_cache()
    return encoded


def save_diffusers_lora(transformer, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_state = get_peft_model_state_dict(transformer)
    clean_state = {k.replace("base_model.model.", ""): v for k, v in raw_state.items()}
    QwenImage21Pipeline.save_lora_weights(
        save_directory=str(out_dir),
        transformer_lora_layers=clean_state,
        safe_serialization=True,
    )
    transformer.save_pretrained(str(out_dir / "peft_adapter"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-json", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--model-id", default="chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized")
    ap.add_argument("--subfolder", default="qwen-image-2.1-step90000-NF4-bnb")
    ap.add_argument("--base-model-id", default="Qwen/Qwen-Image-2.1")
    ap.add_argument("--resolution", type=int, default=768)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--beta", type=float, default=200.0)
    ap.add_argument("--sft-weight", type=float, default=1.0)
    ap.add_argument("--max-gpu-watts", type=float, default=695.0)
    ap.add_argument("--my-gpu-idx", type=int, default=1)
    ap.add_argument("--init-lora", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16

    pairs = json.loads(args.pairs_json.read_text())
    print(f"[train] loaded {len(pairs)} filtered pairs from {args.pairs_json}", flush=True)

    cache_path = args.cache_dir / f"encoded_qwen21_{args.resolution}.pt"
    encoded = pre_encode_dataset(pairs, cache_path, args.base_model_id, args.resolution, device)

    print(f"[train] loading NF4 QwenImage21Transformer2DModel {args.model_id}/{args.subfolder}...", flush=True)
    transformer = QwenImage21Transformer2DModel.from_pretrained(
        args.model_id,
        subfolder=args.subfolder,
        torch_dtype=dtype,
    ).to(device)
    transformer.requires_grad_(False)
    transformer.enable_gradient_checkpointing()

    if args.init_lora is not None and args.init_lora.exists():
        print(f"[train] warm-starting Continual QLoRA from {args.init_lora}...", flush=True)
        transformer = PeftModel.from_pretrained(transformer, str(args.init_lora), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.rank,
            lora_alpha=args.alpha,
            lora_dropout=0.05,
            target_modules=["to_q", "to_k", "to_v", "to_out.0", "gate_layer", "out", "proj"],
            bias="none",
        )
        transformer = get_peft_model(transformer, lora_cfg)
    transformer.print_trainable_parameters()

    trainable = [p for p in transformer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    total_steps = math.ceil(len(encoded) * args.epochs / args.grad_accum)
    warmup_steps = max(2, int(0.1 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "train_log.jsonl"

    global_step = 0
    opt_step = 0
    rng = np.random.default_rng(args.seed)
    t_start = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(encoded))
        ep_losses, ep_dpo, ep_sft, ep_margins, ep_acc = [], [], [], [], []
        optimizer.zero_grad(set_to_none=True)

        for i, idx in enumerate(order):
            if i % args.grad_accum == 0:
                wait_safe(my_gpu_idx=args.my_gpu_idx, max_watts=args.max_gpu_watts)
            item = encoded[int(idx)]

            pe = item["prompt_embeds"].to(device, dtype=dtype)
            pe_mask = item["prompt_embeds_mask"].to(device) if item["prompt_embeds_mask"] is not None else None
            img_mask = item["img_mask"].to(device)
            img_shapes = item["img_shapes"]
            z_w = item["z_w"].to(device, dtype=dtype)
            z_l = item["z_l"].to(device, dtype=dtype)

            # Shared noise + logit-normal continuous flow-matching timestep in (0.02, 0.98)
            eps = torch.randn_like(z_w)
            t_val = torch.sigmoid(torch.randn((1,), device=device, dtype=torch.float32)).clamp(0.02, 0.98)
            t_b = t_val.to(dtype)
            t_3d = t_b.view(1, 1, 1)

            x_w = (1.0 - t_3d) * z_w + t_3d * eps
            x_l = (1.0 - t_3d) * z_l + t_3d * eps
            v_w = eps - z_w
            v_l = eps - z_l

            # Reference pass (adapter disabled, no grad)
            with torch.no_grad():
                with transformer.disable_adapter():
                    ref_w = transformer(
                        hidden_states=x_w,
                        encoder_hidden_states=pe,
                        timestep=t_b,
                        img_shapes=img_shapes,
                        img_mask=img_mask,
                        encoder_hidden_states_mask=pe_mask,
                        return_dict=False,
                    )[0][:, -z_w.size(1) :]
                    ref_l = transformer(
                        hidden_states=x_l,
                        encoder_hidden_states=pe,
                        timestep=t_b,
                        img_shapes=img_shapes,
                        img_mask=img_mask,
                        encoder_hidden_states_mask=pe_mask,
                        return_dict=False,
                    )[0][:, -z_l.size(1) :]
                ref_loss_w = F.mse_loss(ref_w.float(), v_w.float())
                ref_loss_l = F.mse_loss(ref_l.float(), v_l.float())

            # Policy pass (adapter enabled, grad)
            pol_w = transformer(
                hidden_states=x_w,
                encoder_hidden_states=pe,
                timestep=t_b,
                img_shapes=img_shapes,
                img_mask=img_mask,
                encoder_hidden_states_mask=pe_mask,
                return_dict=False,
            )[0][:, -z_w.size(1) :]
            pol_l = transformer(
                hidden_states=x_l,
                encoder_hidden_states=pe,
                timestep=t_b,
                img_shapes=img_shapes,
                img_mask=img_mask,
                encoder_hidden_states_mask=pe_mask,
                return_dict=False,
            )[0][:, -z_l.size(1) :]

            pol_loss_w = F.mse_loss(pol_w.float(), v_w.float())
            pol_loss_l = F.mse_loss(pol_l.float(), v_l.float())

            # Diffusion-DPO objective + winner SFT anchor, scaled by GRPO group advantage
            adv_w = float(item.get("advantage_weight", 1.0))
            model_diff = pol_loss_w - pol_loss_l
            ref_diff = ref_loss_w - ref_loss_l
            inside = -0.5 * args.beta * (model_diff - ref_diff)
            dpo_loss = -F.logsigmoid(inside)
            sft_loss = pol_loss_w
            loss = (adv_w * dpo_loss + args.sft_weight * sft_loss) / args.grad_accum
            loss.backward()

            ep_losses.append(float(loss.item() * args.grad_accum))
            ep_dpo.append(float(dpo_loss.item()))
            ep_sft.append(float(sft_loss.item()))
            ep_margins.append(float(inside.item()))
            ep_acc.append(1.0 if inside.item() > 0 else 0.0)
            global_step += 1

            if (i + 1) % args.grad_accum == 0 or (i + 1) == len(encoded):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

            if (i + 1) % 20 == 0:
                print(
                    f"[train] ep {epoch} {i+1}/{len(encoded)} | "
                    f"loss={np.mean(ep_losses):.4f} dpo={np.mean(ep_dpo):.4f} "
                    f"sft={np.mean(ep_sft):.4f} margin={np.mean(ep_margins):.3f} "
                    f"acc={np.mean(ep_acc):.2f} ({time.monotonic()-t_start:.0f}s)",
                    flush=True,
                )

        rec = {
            "epoch": epoch,
            "opt_step": opt_step,
            "lr": float(scheduler.get_last_lr()[0]),
            "loss": round(float(np.mean(ep_losses)), 4),
            "dpo_loss": round(float(np.mean(ep_dpo)), 4),
            "sft_loss": round(float(np.mean(ep_sft)), 4),
            "margin": round(float(np.mean(ep_margins)), 4),
            "implicit_acc": round(float(np.mean(ep_acc)), 4),
            "elapsed_s": round(time.monotonic() - t_start, 1),
        }
        with log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[train] ep {epoch}/{args.epochs}: {json.dumps(rec)}", flush=True)

        if epoch in (2, 4, 6, 8) or epoch == args.epochs:
            ckpt = args.output_dir / f"checkpoint-ep{epoch}"
            save_diffusers_lora(transformer, ckpt)
            print(f"[train] saved LoRA checkpoint -> {ckpt}", flush=True)

    print("[train] PROJECT C QLoRA TRAINING COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
