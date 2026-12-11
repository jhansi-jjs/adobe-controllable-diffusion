# Controllable Diffusion & Token-Merged Spatial Guidance

A modular generative vision research repository targeting **Adobe Research** workflows. It investigates whether **training-free cross-attention layout biasing** combined with **bipartite soft-matching Token Merging (ToMe)** enforces compositional bounding-box placement while cutting inference latency on 6 GB VRAM consumer GPUs.

---

## 1. Research Hypothesis & Architecture

1. **Spatial Cross-Attention Biasing (`CrossAttentionLayoutController`):** Injecting additive region-masked biases into UNet cross-attention logits during early denoising steps (`t >= 0.55 * T`) anchors subject tokens to user bounding boxes without retraining.
2. **Bipartite Token Merging (`BipartiteTokenMerger`):** Merging redundant self-attention tokens (`r = 0.25`, `r = 0.50`) cuts quadratic attention cost while exact unmerging preserves layout geometry.
3. **Subject-Consistency LoRA (`train.py`):** Rank-8 PEFT LoRA adapters on `to_q/to_k/to_v/to_out.0` recover fine-grained subject fidelity.

```text
adobe-controllable-diffusion/
├── model.py              # BipartiteTokenMerger, AttentionMapStore, ControllableAttnProcessor, Pipeline
├── train.py              # PEFT LoRA fine-tuning with gradient checkpointing & JSON loss logging
├── eval.py               # 150-prompt benchmark: FID, CLIP-Score, Box Attn Ratio, Latency, Peak VRAM
├── analyze_results.py    # Pareto curve, LoRA loss curve, and failure-mode visual grid generator
├── configs/
│   └── rtx4050_6gb.yaml  # 6 GB VRAM execution preset
├── data/
│   └── prompts_150.jsonl # 150 compositional product-photography prompts with target bounding boxes
├── notebooks/
│   └── exploration.ipynb # Exploratory scratchpad (production modules stay at root)
├── tests/
│   └── test_pipeline.py  # Unit tests for ToMe math, layout bias masks, and dataset schema
└── results/              # Generated JSON/CSV metrics, curves, attention maps & failure grids
```

---

## 2. Ablation & Benchmark Table

Run the 150-prompt benchmark to measure all variants and automatically populate this table (`--update-readme`):

```bash
pip install -r requirements.txt
python eval.py --prompts data/prompts_150.jsonl --limit 150 --update-readme
python analyze_results.py
```

<!-- BENCHMARK_TABLE_START -->
| Variant | ToMe Ratio | Layout Control | FID (↓) | CLIP-Score (↑) | Box Attn Ratio (↑) | Latency ms (↓) | Peak VRAM MB |
|---|---:|:---:|---:|---:|---:|---:|---:|
| `baseline` | 0.00 | No | _pending run_ | _pending run_ | _pending run_ | _pending run_ | _pending run_ |
| `layout_control` | 0.00 | Yes | _pending run_ | _pending run_ | _pending run_ | _pending run_ | _pending run_ |
| `layout_tome_25` | 0.25 | Yes | _pending run_ | _pending run_ | _pending run_ | _pending run_ | _pending run_ |
| `layout_tome_50` | 0.50 | Yes | _pending run_ | _pending run_ | _pending run_ | _pending run_ | _pending run_ |
<!-- BENCHMARK_TABLE_END -->

---

## 3. Visual Artifacts & Error Analysis (`results/`)

Running `python analyze_results.py` outputs the following artifacts into `results/`:
- **Speed vs. Quality Pareto Curve:** `results/pareto_latency_clip.png`
- **LoRA Training Loss Curve:** `results/lora_loss_curve.png`
- **Side-by-Side Failure Grid (with Target BBox Overlays):** `results/failure_modes.png`

### Diagnostic Failure-Mode Taxonomy
| Failure Case | Root Cause | Mitigation |
|---|---|---|
| **1. Attribute / Prompt Bleeding** | High-salience adjectives leak outside narrow boxes when `layout_guidance_scale > 3.0`. | Decay bias after 45% of denoising steps (`layout_stop_fraction: 0.45`). |
| **2. Small-Box Collapse** | Regions covering `< 8%` image area fall below the `16x16` UNet bottleneck resolution. | Apply attention biasing on `32x32` decoder cross-attention layers as well. |
| **3. Over-Merging Texture Loss (`r = 0.50`)** | Aggressive self-attention token merging blurs fine specular edges and typography. | Cap ToMe at `r = 0.25` for crisp product renders. |

---

## 4. Running Tests

```bash
pytest tests/ -v
```
