"""
Lightweight LoRA fine-tuning script for subject-consistent / style-controlled diffusion.

Uses PEFT LoRA adapters on UNet attention projections with gradient checkpointing
so training fits inside 6 GB VRAM (RTX 4050) or Colab T4.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import List

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class ImagePromptDataset(Dataset):
    """Loads (image, prompt) pairs from a JSONL manifest inside data_dir."""

    def __init__(self, manifest_path: Path, resolution: int = 512) -> None:
        self.records: List[dict] = []
        with manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.records.append(json.loads(line))
        self.root = manifest_path.parent
        self.transform = transforms.Compose(
            [
                transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.CenterCrop(resolution),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        img = Image.open(self.root / rec["image"]).convert("RGB")
        return {"pixel_values": self.transform(img), "prompt": rec["prompt"]}


def train_lora(args: argparse.Namespace) -> None:
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from peft import LoraConfig, get_peft_model
    from transformers import CLIPTextModel, CLIPTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight_dtype = torch.float16 if device.type == "cuda" else torch.float32

    tokenizer = CLIPTokenizer.from_pretrained(args.model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.model_id, subfolder="text_encoder").to(
        device, dtype=weight_dtype
    )
    vae = AutoencoderKL.from_pretrained(args.model_id, subfolder="vae").to(
        device, dtype=weight_dtype
    )
    unet = UNet2DConditionModel.from_pretrained(args.model_id, subfolder="unet").to(
        device, dtype=weight_dtype
    )
    noise_scheduler = DDPMScheduler.from_pretrained(args.model_id, subfolder="scheduler")

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)
    if args.gradient_checkpointing:
        unet.enable_gradient_checkpointing()

    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_rank,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    unet = get_peft_model(unet, lora_cfg)
    trainable_params = sum(p.numel() for p in unet.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in unet.parameters())
    print(f"LoRA trainable params: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")

    dataset = ImagePromptDataset(Path(args.manifest), resolution=args.resolution)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(
        [p for p in unet.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=1e-2,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    history = []
    global_step = 0
    unet.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    for epoch in range(args.epochs):
        for batch in loader:
            pixel_values = batch["pixel_values"].to(device, dtype=weight_dtype)
            latents = vae.encode(pixel_values).latent_dist.sample() * vae.config.scaling_factor

            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=device
            ).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            input_ids = tokenizer(
                batch["prompt"],
                padding="max_length",
                max_length=tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            ).input_ids.to(device)
            encoder_hidden_states = text_encoder(input_ids)[0]

            model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample
            loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            optimizer.step()

            global_step += 1
            history.append({"step": global_step, "epoch": epoch, "loss": float(loss.item())})
            if global_step % 10 == 0 or global_step == 1:
                print(f"[epoch={epoch} step={global_step}] mse_loss={loss.item():.4f}")
            if args.max_steps and global_step >= args.max_steps:
                break
        if args.max_steps and global_step >= args.max_steps:
            break

    elapsed_s = time.perf_counter() - t0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024**2) if device.type == "cuda" else 0.0
    )

    unet.save_pretrained(output_dir)
    summary = {
        "model_id": args.model_id,
        "lora_rank": args.lora_rank,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "steps": global_step,
        "elapsed_seconds": round(elapsed_s, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "history": history,
    }
    (results_dir / "train_history.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved LoRA weights to {output_dir} and training log to results/train_history.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train subject-consistency LoRA adapter.")
    parser.add_argument("--model-id", default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--manifest", required=True, help="Path to train_manifest.jsonl")
    parser.add_argument("--output-dir", default="checkpoints/lora_subject")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gradient-checkpointing", action="store_true", default=True)
    return parser.parse_args()


if __name__ == "__main__":
    train_lora(parse_args())
