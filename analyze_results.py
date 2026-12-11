"""
Generates visual research artifacts and failure-mode analyses in results/.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw


def plot_pareto(summary: List[dict], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=160)
    for row in summary:
        x = row["mean_latency_ms"]
        y = row["mean_clip_score"]
        ax.scatter(x, y, s=110)
        ax.annotate(
            f"{row['variant']}\n(box={row['mean_box_attn_ratio']:.2f})",
            (x, y),
            textcoords="offset points",
            xytext=(8, 4),
            fontsize=8,
        )
    ax.set_xlabel("Mean Inference Latency (ms / image) [lower is better]")
    ax.set_ylabel("Mean CLIP-Score [higher is better]")
    ax.set_title("Speed vs. Semantic Fidelity Pareto Curve")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_training_loss(train_json: Path, out_path: Path) -> None:
    if not train_json.exists():
        return
    data = json.loads(train_json.read_text(encoding="utf-8"))
    hist = data.get("history", [])
    if not hist:
        return
    steps = [h["step"] for h in hist]
    losses = [h["loss"] for h in hist]
    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=160)
    ax.plot(steps, losses, linewidth=1.6)
    ax.set_xlabel("Optimization Step")
    ax.set_ylabel("Diffusion MSE Loss")
    ax.set_title(f"LoRA Subject-Consistency Training Curve (r={data.get('lora_rank')})")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def build_failure_grid(
    per_sample_csv: Path, prompts_jsonl: Path, out_path: Path, top_k: int = 3
) -> None:
    prompts = {
        json.loads(line)["id"]: json.loads(line)
        for line in prompts_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    rows = []
    with per_sample_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["variant"] == "layout_tome_25":
                r["box_attn_ratio"] = float(r["box_attn_ratio"])
                r["clip_score"] = float(r["clip_score"])
                rows.append(r)
    if not rows:
        return

    worst = sorted(rows, key=lambda x: x["box_attn_ratio"])[:top_k]
    fig, axes = plt.subplots(1, len(worst), figsize=(4.5 * len(worst), 4.8), dpi=160)
    if len(worst) == 1:
        axes = [axes]

    for ax, r in zip(axes, worst):
        img = Image.open(r["image_path"]).convert("RGB")
        draw = ImageDraw.Draw(img)
        w, h = img.size
        for reg in prompts.get(r["id"], {}).get("regions", []):
            x1, y1, x2, y2 = reg["bbox"]
            draw.rectangle([x1 * w, y1 * h, x2 * w, y2 * h], outline=(255, 60, 60), width=3)
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(
            f"{r['id']} | box={r['box_attn_ratio']:.2f}, CLIP={r['clip_score']:.1f}\n{r['prompt'][:44]}...",
            fontsize=8,
        )
    fig.suptitle("Lowest Spatial-Alignment Failure Modes (Red = Target BBox)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--prompts", default="data/prompts_150.jsonl")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    summary_path = res_dir / "benchmark_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        plot_pareto(summary, res_dir / "pareto_latency_clip.png")

    plot_training_loss(res_dir / "train_history.json", res_dir / "lora_loss_curve.png")

    csv_path = res_dir / "per_sample_metrics.csv"
    if csv_path.exists():
        build_failure_grid(csv_path, Path(args.prompts), res_dir / "failure_modes.png")


if __name__ == "__main__":
    main()
