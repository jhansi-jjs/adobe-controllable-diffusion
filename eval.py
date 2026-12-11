"""
Benchmark & Ablation Evaluator for Controllable Diffusion.

Evaluates 100-200 prompt-layout pairs across ablation variants and reports:
- FID (against reference images when provided, or Baseline distribution for relative FID)
- CLIP-Score (ViT-B/32 cosine similarity * 100)
- Box Attention Alignment Ratio (cross-attention mass inside target bounding box)
- Inference Latency (ms / image)
- Peak GPU VRAM (MB)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
from PIL import Image

from model import (
    ControllableDiffusionPipeline,
    DiffusionVariantConfig,
    LayoutRegion,
)

VARIANTS: Dict[str, Dict] = {
    "baseline": {"use_layout_control": False, "tome_ratio": 0.0},
    "layout_control": {"use_layout_control": True, "tome_ratio": 0.0, "layout_guidance_scale": 2.5},
    "layout_tome_25": {"use_layout_control": True, "tome_ratio": 0.25, "layout_guidance_scale": 2.5},
    "layout_tome_50": {"use_layout_control": True, "tome_ratio": 0.50, "layout_guidance_scale": 2.5},
}


def load_prompts(path: Path, limit: Optional[int] = None) -> List[dict]:
    items: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items[:limit] if limit else items


class ClipScorer:
    """Computes CLIP image-text similarity using transformers CLIPModel."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32") -> None:
        from transformers import CLIPModel, CLIPProcessor

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()

    @torch.inference_mode()
    def score(self, image: Image.Image, prompt: str) -> float:
        inputs = self.processor(
            text=[prompt], images=image, return_tensors="pt", padding=True, truncation=True
        ).to(self.device)
        outputs = self.model(**inputs)
        img_emb = outputs.image_embeds / outputs.image_embeds.norm(dim=-1, keepdim=True)
        txt_emb = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
        return float((img_emb * txt_emb).sum().item() * 100.0)


def compute_fid_from_folders(real_dir: Path, gen_dir: Path) -> Optional[float]:
    """Compute Frechet Inception Distance between two image directories via torchmetrics."""
    real_files = sorted(real_dir.glob("*.png")) + sorted(real_dir.glob("*.jpg"))
    gen_files = sorted(gen_dir.glob("*.png")) + sorted(gen_dir.glob("*.jpg"))
    if len(real_files) < 2 or len(gen_files) < 2:
        return None

    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchvision.transforms.functional import pil_to_tensor, resize

    device = "cuda" if torch.cuda.is_available() else "cpu"
    fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device)

    def _load_batch(paths: List[Path], is_real: bool) -> None:
        batch = []
        for p in paths:
            t = resize(pil_to_tensor(Image.open(p).convert("RGB")), [299, 299])
            batch.append(t)
            if len(batch) == 16:
                fid.update(torch.stack(batch).to(device), real=is_real)
                batch.clear()
        if batch:
            fid.update(torch.stack(batch).to(device), real=is_real)

    _load_batch(real_files, is_real=True)
    _load_batch(gen_files, is_real=False)
    return float(fid.compute().item())


def update_readme_table(readme_path: Path, summary_rows: List[dict]) -> None:
    """Replace benchmark table markers in README.md with observed experimental metrics."""
    if not readme_path.exists():
        return
    content = readme_path.read_text(encoding="utf-8")
    lines = [
        "| Variant | ToMe Ratio | Layout Control | FID (↓) | CLIP-Score (↑) | Box Attn Ratio (↑) | Latency ms (↓) | Peak VRAM MB |",
        "|---|---:|:---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        fid_str = f"{r['fid']:.2f}" if r["fid"] is not None else "ref-baseline"
        lines.append(
            f"| `{r['variant']}` | {r['tome_ratio']:.2f} | "
            f"{'Yes' if r['use_layout_control'] else 'No'} | "
            f"{fid_str} | {r['mean_clip_score']:.2f} | "
            f"{r['mean_box_attn_ratio']:.3f} | {r['mean_latency_ms']:.1f} | {r['peak_vram_mb']:.0f} |"
        )
    table_md = "\n".join(lines)
    pattern = r"(<!-- BENCHMARK_TABLE_START -->).*?(<!-- BENCHMARK_TABLE_END -->)"
    replacement = f"\\1\n{table_md}\n\\2"
    updated = re.sub(pattern, replacement, content, flags=re.DOTALL)
    readme_path.write_text(updated, encoding="utf-8")


def run_benchmark(args: argparse.Namespace) -> None:
    prompts = load_prompts(Path(args.prompts), limit=args.limit)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    clip_scorer = ClipScorer()
    variant_names = args.variants.split(",")
    summary_rows: List[dict] = []
    per_sample_rows: List[dict] = []

    for vname in variant_names:
        vspec = VARIANTS[vname]
        cfg = DiffusionVariantConfig(
            name=vname,
            model_id=args.model_id,
            use_layout_control=vspec["use_layout_control"],
            layout_guidance_scale=vspec.get("layout_guidance_scale", 2.5),
            tome_ratio=vspec["tome_ratio"],
            num_inference_steps=args.steps,
            height=args.resolution,
            width=args.resolution,
            low_vram=args.low_vram,
        )
        pipeline = ControllableDiffusionPipeline(cfg)
        v_img_dir = out_root / "images" / vname
        v_img_dir.mkdir(parents=True, exist_ok=True)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        clip_scores, box_ratios, latencies = [], [], []
        for idx, item in enumerate(prompts):
            regions = [
                LayoutRegion(phrase=r["phrase"], bbox=tuple(r["bbox"]))
                for r in item.get("regions", [])
            ]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            img, diag = pipeline.generate(item["prompt"], regions=regions, seed=args.seed + idx)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - t0) * 1000.0

            img_path = v_img_dir / f"{item['id']}.png"
            img.save(img_path)

            cscore = clip_scorer.score(img, item["prompt"])
            clip_scores.append(cscore)
            box_ratios.append(diag["box_attention_ratio"])
            latencies.append(latency_ms)

            per_sample_rows.append(
                {
                    "id": item["id"],
                    "variant": vname,
                    "category": item.get("category", "general"),
                    "prompt": item["prompt"],
                    "clip_score": round(cscore, 3),
                    "box_attn_ratio": round(diag["box_attention_ratio"], 4),
                    "latency_ms": round(latency_ms, 2),
                    "image_path": str(img_path),
                }
            )

        peak_vram_mb = (
            torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
        )

        ref_dir = Path(args.reference_dir) if args.reference_dir else (out_root / "images" / "baseline")
        fid_val = None
        if ref_dir.exists() and (vname != "baseline" or args.reference_dir):
            fid_val = compute_fid_from_folders(ref_dir, v_img_dir)

        summary_rows.append(
            {
                "variant": vname,
                "num_samples": len(prompts),
                "use_layout_control": cfg.use_layout_control,
                "tome_ratio": cfg.tome_ratio,
                "fid": round(fid_val, 3) if fid_val is not None else None,
                "mean_clip_score": round(sum(clip_scores) / len(clip_scores), 3),
                "mean_box_attn_ratio": round(sum(box_ratios) / len(box_ratios), 4),
                "mean_latency_ms": round(sum(latencies) / len(latencies), 2),
                "peak_vram_mb": round(peak_vram_mb, 1),
            }
        )
        del pipeline
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    (out_root / "benchmark_summary.json").write_text(
        json.dumps(summary_rows, indent=2), encoding="utf-8"
    )
    with (out_root / "per_sample_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_sample_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_sample_rows)

    if args.update_readme:
        update_readme_table(Path("README.md"), summary_rows)
    print(json.dumps(summary_rows, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run controllable diffusion benchmark.")
    parser.add_argument("--model-id", default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--prompts", default="data/prompts_150.jsonl")
    parser.add_argument("--variants", default="baseline,layout_control,layout_tome_25,layout_tome_50")
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reference-dir", default="")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--low-vram", action="store_true", default=True)
    parser.add_argument("--update-readme", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_benchmark(parse_args())
