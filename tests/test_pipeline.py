"""Unit tests for controllable diffusion primitives and dataset schema."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from model import (  # noqa: E402
    AttentionMapStore,
    BipartiteTokenMerger,
    LayoutRegion,
    build_layout_bias_mask,
)


def test_tome_merge_unmerge_preserves_shape() -> None:
    merger = BipartiteTokenMerger(ratio=0.25)
    x = torch.randn(2, 256, 64)
    merged, ctx = merger.merge_and_unmerge(x)
    assert merged.shape[0] == 2
    assert merged.shape[1] < 256
    assert merged.shape[2] == 64

    restored = BipartiteTokenMerger.unmerge(merged, ctx)
    assert restored.shape == x.shape


def test_tome_zero_ratio_is_identity() -> None:
    merger = BipartiteTokenMerger(ratio=0.0)
    x = torch.randn(1, 64, 32)
    out, ctx = merger.merge_and_unmerge(x)
    assert ctx is None
    assert torch.allclose(out, x)


def test_layout_bias_mask_boosts_inside_box() -> None:
    regions = [LayoutRegion(phrase="red bottle", bbox=(0.0, 0.0, 0.5, 0.5), token_indices=[2, 3])]
    bias = build_layout_bias_mask(
        regions=regions,
        spatial_hw=16 * 16,
        seq_len=77,
        scale=2.0,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert bias is not None
    assert bias.shape == (1, 256, 77)
    grid = bias[0, :, 2].view(16, 16)
    assert float(grid[0:8, 0:8].mean()) > float(grid[8:16, 8:16].mean())


def test_attention_store_box_ratio() -> None:
    store = AttentionMapStore()
    store.current_step = 0
    # 16x16 spatial, 10 tokens; put all mass in top-left quadrant for token 1.
    probs = torch.zeros(1, 4, 256, 10)
    grid = torch.zeros(16, 16)
    grid[0:8, 0:8] = 1.0
    probs[:, :, :, 1] = grid.view(1, 1, 256)
    store.record(probs, spatial_size=256)

    ratio = store.compute_box_attention_ratio(
        [LayoutRegion(phrase="subject", bbox=(0.0, 0.0, 0.5, 0.5), token_indices=[1])]
    )
    assert ratio == pytest.approx(1.0, abs=1e-5)


def test_prompts_dataset_schema() -> None:
    path = Path(__file__).resolve().parents[1] / "data" / "prompts_150.jsonl"
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 150
    for line in lines:
        rec = json.loads(line)
        assert "id" in rec and "prompt" in rec and "regions" in rec
        for reg in rec["regions"]:
            x1, y1, x2, y2 = reg["bbox"]
            assert 0.0 <= x1 < x2 <= 1.0
            assert 0.0 <= y1 < y2 <= 1.0
