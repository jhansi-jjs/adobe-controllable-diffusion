"""
Controllable Diffusion Pipeline with Training-Free Cross-Attention Layout Guidance
and Bipartite Soft-Matching Token Merging (ToMe).

Designed for memory-constrained GPUs (e.g., 6 GB RTX 4050) as well as A100/T4 runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LayoutRegion:
    """Normalized bounding box [x1, y1, x2, y2] in [0, 1] paired with token indices."""

    phrase: str
    bbox: Tuple[float, float, float, float]
    token_indices: List[int] = field(default_factory=list)


@dataclass
class DiffusionVariantConfig:
    """Configuration for controllable diffusion ablations."""

    name: str = "baseline"
    model_id: str = "runwayml/stable-diffusion-v1-5"
    use_layout_control: bool = False
    layout_guidance_scale: float = 2.5
    layout_stop_fraction: float = 0.45
    tome_ratio: float = 0.0
    lora_weights_path: Optional[str] = None
    num_inference_steps: int = 25
    guidance_scale: float = 7.5
    height: int = 512
    width: int = 512
    dtype: str = "float16"
    low_vram: bool = True


class BipartiteTokenMerger(nn.Module):
    """
    Bipartite Soft-Matching Token Merging (Bolya et al., ToMe) for 2D spatial tokens.

    Reduces self-attention sequence length by merging redundant adjacent/similar tokens
    before QKV projection and unmerging them afterward to preserve spatial geometry.
    """

    def __init__(self, ratio: float = 0.25, sx: int = 2, sy: int = 2) -> None:
        super().__init__()
        if not 0.0 <= ratio < 0.75:
            raise ValueError(f"tome ratio must be in [0.0, 0.75), got {ratio}")
        self.ratio = ratio
        self.sx = sx
        self.sy = sy

    def compute_merge_indices(
        self, x: torch.Tensor
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], int]:
        """
        Compute bipartite source->destination merge indices for tokens x of shape (B, N, C).

        Returns:
            src_idx: (B, r) indices into source partition
            dst_idx: (B, r) matched indices in destination partition
            unmerge_gather: (B, N, 1) mapping to reconstruct original N tokens
            num_dst: number of destination tokens kept
        """
        b, n, c = x.shape
        r = int(n * self.ratio)
        if r <= 0 or n < 4:
            return None, None, None, n

        # Strided 2D-aware alternating partition so destination tokens stay spatially spread.
        all_idx = torch.arange(n, device=x.device)
        dst_mask = (all_idx % (self.sx * self.sy)) == 0
        dst_positions = all_idx[dst_mask]
        src_positions = all_idx[~dst_mask]

        r = min(r, src_positions.numel(), dst_positions.numel())
        if r <= 0:
            return None, None, None, n

        x_norm = F.normalize(x.detach(), dim=-1)
        src_feats = x_norm[:, src_positions, :]
        dst_feats = x_norm[:, dst_positions, :]

        # Cosine similarity between source and destination partitions: (B, N_src, N_dst).
        scores = torch.bmm(src_feats, dst_feats.transpose(1, 2))
        node_max, node_idx = scores.max(dim=-1)  # (B, N_src)

        # Pick top-r most redundant source tokens to merge into their closest destination token.
        edge_idx = node_max.argsort(dim=-1, descending=True)
        merge_src_local = edge_idx[:, :r]  # (B, r)
        keep_src_local = edge_idx[:, r:]  # (B, N_src - r)
        merge_dst_local = node_idx.gather(dim=-1, index=merge_src_local)  # (B, r)

        return (
            src_positions,
            dst_positions,
            (merge_src_local, keep_src_local, merge_dst_local),
            dst_positions.numel(),
        )

    def merge_and_unmerge(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, ...]]]:
        """Merge tokens and return (merged_x, restore_context) for exact unmerging."""
        if self.ratio <= 0.0:
            return x, None

        b, n, c = x.shape
        src_pos, dst_pos, idx_tuple, _ = self.compute_merge_indices(x)
        if idx_tuple is None:
            return x, None

        merge_src_local, keep_src_local, merge_dst_local = idx_tuple
        src_tokens = x[:, src_pos, :]
        dst_tokens = x[:, dst_pos, :]

        # Gather tokens to keep unmerged and tokens to merge.
        keep_idx_exp = keep_src_local.unsqueeze(-1).expand(-1, -1, c)
        kept_src = src_tokens.gather(dim=1, index=keep_idx_exp)

        merge_idx_exp = merge_src_local.unsqueeze(-1).expand(-1, -1, c)
        merged_src = src_tokens.gather(dim=1, index=merge_idx_exp)

        # Average-pool merged source tokens into their matched destination tokens.
        dst_sum = dst_tokens.clone()
        dst_counts = torch.ones((b, dst_tokens.shape[1], 1), device=x.device, dtype=x.dtype)
        dst_target_exp = merge_dst_local.unsqueeze(-1).expand(-1, -1, c)
        dst_sum.scatter_add_(dim=1, index=dst_target_exp, src=merged_src)
        dst_counts.scatter_add_(
            dim=1,
            index=merge_dst_local.unsqueeze(-1),
            src=torch.ones((b, merge_src_local.shape[1], 1), device=x.device, dtype=x.dtype),
        )
        merged_dst = dst_sum / dst_counts

        merged_x = torch.cat([merged_dst, kept_src], dim=1)
        context = (n, src_pos, dst_pos, merge_src_local, keep_src_local, merge_dst_local)
        return merged_x, context

    @staticmethod
    def unmerge(y: torch.Tensor, context: Optional[Tuple[torch.Tensor, ...]]) -> torch.Tensor:
        """Restore merged token sequence back to original length N."""
        if context is None:
            return y

        n, src_pos, dst_pos, merge_src_local, keep_src_local, merge_dst_local = context
        b, _, c = y.shape
        num_dst = dst_pos.numel()

        out_dst = y[:, :num_dst, :]
        out_kept_src = y[:, num_dst:, :]

        # Merged source tokens inherit the updated representation of their destination token.
        unmerged_src_vals = out_dst.gather(
            dim=1, index=merge_dst_local.unsqueeze(-1).expand(-1, -1, c)
        )

        src_restored = torch.empty((b, src_pos.numel(), c), device=y.device, dtype=y.dtype)
        src_restored.scatter_(
            dim=1,
            index=keep_src_local.unsqueeze(-1).expand(-1, -1, c),
            src=out_kept_src,
        )
        src_restored.scatter_(
            dim=1,
            index=merge_src_local.unsqueeze(-1).expand(-1, -1, c),
            src=unmerged_src_vals,
        )

        out = torch.empty((b, n, c), device=y.device, dtype=y.dtype)
        out[:, dst_pos, :] = out_dst
        out[:, src_pos, :] = src_restored
        return out


class AttentionMapStore:
    """Collects cross-attention spatial maps per denoising step for evaluation & heatmaps."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.maps: Dict[int, List[torch.Tensor]] = {}
        self.active_regions: List[LayoutRegion] = []
        self.current_step: int = 0
        self.apply_layout: bool = False
        self.layout_guidance_scale: float = 2.5

    def record(self, attn_probs: torch.Tensor, spatial_size: int) -> None:
        # Keep only downsampled 16x16 or 32x32 maps on CPU to keep VRAM minimal.
        side = int(math.isqrt(spatial_size))
        if side * side != spatial_size or side > 32:
            return
        # Average over heads; keep batch index -1 (conditional branch in CFG).
        cond_probs = attn_probs[-1].mean(dim=0)  # (HW, seq_len)
        self.maps.setdefault(self.current_step, []).append(cond_probs.detach().cpu())

    def compute_box_attention_ratio(self, regions: List[LayoutRegion]) -> float:
        """Measure fraction of target-token cross-attention falling inside its target bbox."""
        if not self.maps or not regions:
            return 0.0
        ratios: List[float] = []
        for step_maps in self.maps.values():
            for amap in step_maps:
                hw, seq_len = amap.shape
                side = int(math.isqrt(hw))
                for reg in regions:
                    valid_idx = [idx for idx in reg.token_indices if 0 <= idx < seq_len]
                    if not valid_idx:
                        continue
                    token_map = amap[:, valid_idx].mean(dim=-1).view(side, side)
                    x1, y1, x2, y2 = reg.bbox
                    ix1 = max(0, min(side - 1, int(math.floor(x1 * side))))
                    ix2 = max(ix1 + 1, min(side, int(math.ceil(x2 * side))))
                    iy1 = max(0, min(side - 1, int(math.floor(y1 * side))))
                    iy2 = max(iy1 + 1, min(side, int(math.ceil(y2 * side))))
                    total_mass = float(token_map.sum().item()) + 1e-8
                    box_mass = float(token_map[iy1:iy2, ix1:ix2].sum().item())
                    ratios.append(box_mass / total_mass)
        return float(sum(ratios) / len(ratios)) if ratios else 0.0


def build_layout_bias_mask(
    regions: List[LayoutRegion],
    spatial_hw: int,
    seq_len: int,
    scale: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    """
    Build an additive cross-attention logit bias tensor of shape (1, HW, seq_len)
    that boosts target token logits inside each region bbox and mildly suppresses outside.
    """
    side = int(math.isqrt(spatial_hw))
    if side * side != spatial_hw or not regions:
        return None

    bias = torch.zeros((1, side, side, seq_len), device=device, dtype=dtype)
    for reg in regions:
        valid_idx = [i for i in reg.token_indices if 0 <= i < seq_len]
        if not valid_idx:
            continue
        x1, y1, x2, y2 = reg.bbox
        ix1 = max(0, min(side - 1, int(math.floor(x1 * side))))
        ix2 = max(ix1 + 1, min(side, int(math.ceil(x2 * side))))
        iy1 = max(0, min(side - 1, int(math.floor(y1 * side))))
        iy2 = max(iy1 + 1, min(side, int(math.ceil(y2 * side))))

        region_mask = torch.full((side, side), -0.35 * scale, device=device, dtype=dtype)
        region_mask[iy1:iy2, ix1:ix2] = scale
        for tok_i in valid_idx:
            bias[0, :, :, tok_i] += region_mask

    return bias.view(1, spatial_hw, seq_len)


class ControllableAttnProcessor:
    """
    Drop-in Diffusers attention processor combining:
    1. Bipartite Token Merging (ToMe) on self-attention blocks.
    2. Spatial layout logit biasing + map capture on cross-attention blocks.
    """

    def __init__(
        self,
        store: AttentionMapStore,
        tome_merger: Optional[BipartiteTokenMerger] = None,
    ) -> None:
        self.store = store
        self.tome_merger = tome_merger

    def __call__(
        self,
        attn: nn.Module,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = hidden_states
        is_cross = encoder_hidden_states is not None

        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        # Apply ToMe only on self-attention when configured.
        tome_ctx = None
        if not is_cross and self.tome_merger is not None and self.tome_merger.ratio > 0.0:
            hidden_states, tome_ctx = self.tome_merger.merge_and_unmerge(hidden_states)

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )
        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)
        kv_source = encoder_hidden_states if is_cross else hidden_states
        if is_cross and attn.norm_cross:
            kv_source = attn.norm_encoder_hidden_states(kv_source)

        key = attn.to_k(kv_source)
        value = attn.to_v(kv_source)

        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        scores = torch.bmm(query, key.transpose(-1, -2)) * attn.scale

        if is_cross and self.store.apply_layout and self.store.active_regions:
            hw = query.shape[1]
            seq_len = key.shape[1]
            layout_bias = build_layout_bias_mask(
                regions=self.store.active_regions,
                spatial_hw=hw,
                seq_len=seq_len,
                scale=self.store.layout_guidance_scale,
                device=scores.device,
                dtype=scores.dtype,
            )
            if layout_bias is not None:
                # Apply bias to conditional branch (second half of CFG batch) or all if unguided.
                if scores.shape[0] >= 2 * attn.heads:
                    half = scores.shape[0] // 2
                    scores[half:] = scores[half:] + layout_bias
                else:
                    scores = scores + layout_bias

        if attention_mask is not None:
            scores = scores + attention_mask

        attn_probs = F.softmax(scores, dim=-1)
        if is_cross:
            reshaped_probs = attn_probs.view(
                -1, attn.heads, attn_probs.shape[1], attn_probs.shape[2]
            )
            self.store.record(reshaped_probs, spatial_size=attn_probs.shape[1])

        hidden_states = torch.bmm(attn_probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if tome_ctx is not None:
            hidden_states = BipartiteTokenMerger.unmerge(hidden_states, tome_ctx)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(
                batch_size, channel, height, width
            )

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        return hidden_states / attn.rescale_output_factor


class ControllableDiffusionPipeline:
    """High-level wrapper managing Diffusers model loading, variant hooks, and generation."""

    def __init__(self, cfg: DiffusionVariantConfig, device: Optional[str] = None) -> None:
        from diffusers import AutoPipelineForText2Image, DPMSolverMultistepScheduler

        self.cfg = cfg
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch_dtype = torch.float16 if cfg.dtype == "float16" and self.device == "cuda" else torch.float32

        self.pipe = AutoPipelineForText2Image.from_pretrained(
            cfg.model_id,
            torch_dtype=torch_dtype,
            safety_checker=None if "stable-diffusion-v1" in cfg.model_id else None,
        )
        if hasattr(self.pipe, "scheduler") and hasattr(self.pipe.scheduler, "config"):
            try:
                self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                    self.pipe.scheduler.config, use_karras_sigmas=True
                )
            except Exception:
                pass

        if cfg.lora_weights_path:
            self.pipe.load_lora_weights(cfg.lora_weights_path)

        if cfg.low_vram and self.device == "cuda":
            self.pipe.enable_model_cpu_offload()
            if hasattr(self.pipe, "enable_vae_slicing"):
                self.pipe.enable_vae_slicing()
            if hasattr(self.pipe, "enable_attention_slicing"):
                self.pipe.enable_attention_slicing("auto")
        else:
            self.pipe.to(self.device)

        self.store = AttentionMapStore()
        self.tome_merger = (
            BipartiteTokenMerger(ratio=cfg.tome_ratio) if cfg.tome_ratio > 0.0 else None
        )
        self._install_processors()

    def _install_processors(self) -> None:
        if not hasattr(self.pipe, "unet"):
            return
        processors = {}
        for name in self.pipe.unet.attn_processors.keys():
            processors[name] = ControllableAttnProcessor(
                store=self.store,
                tome_merger=self.tome_merger,
            )
        self.pipe.unet.set_attn_processor(processors)

    def resolve_region_tokens(self, prompt: str, regions: List[LayoutRegion]) -> List[LayoutRegion]:
        """Map each region's phrase to CLIP tokenizer token positions in the prompt."""
        tokenizer = getattr(self.pipe, "tokenizer", None)
        if tokenizer is None:
            return regions
        prompt_ids = tokenizer(prompt, add_special_tokens=True).input_ids
        resolved: List[LayoutRegion] = []
        for reg in regions:
            phrase_ids = tokenizer(reg.phrase, add_special_tokens=False).input_ids
            matched_indices: List[int] = []
            if phrase_ids:
                plen = len(phrase_ids)
                for i in range(len(prompt_ids) - plen + 1):
                    if prompt_ids[i : i + plen] == phrase_ids:
                        matched_indices.extend(range(i, i + plen))
            resolved.append(
                LayoutRegion(phrase=reg.phrase, bbox=reg.bbox, token_indices=matched_indices)
            )
        return resolved

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        regions: Optional[List[LayoutRegion]] = None,
        seed: int = 42,
    ) -> Tuple[object, Dict[str, float]]:
        """Generate an image and return (PIL.Image, diagnostics dict)."""
        self.store.reset()
        resolved_regions = self.resolve_region_tokens(prompt, regions or [])
        self.store.active_regions = resolved_regions
        self.store.layout_guidance_scale = self.cfg.layout_guidance_scale
        stop_step = int(self.cfg.num_inference_steps * self.cfg.layout_stop_fraction)

        def step_callback(_pipe, step_idx: int, _timestep: int, callback_kwargs: dict) -> dict:
            self.store.current_step = step_idx
            self.store.apply_layout = (
                self.cfg.use_layout_control and step_idx <= stop_step and bool(resolved_regions)
            )
            return callback_kwargs

        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.store.apply_layout = self.cfg.use_layout_control and bool(resolved_regions)

        result = self.pipe(
            prompt=prompt,
            num_inference_steps=self.cfg.num_inference_steps,
            guidance_scale=self.cfg.guidance_scale,
            height=self.cfg.height,
            width=self.cfg.width,
            generator=generator,
            callback_on_step_end=step_callback,
        )
        image = result.images[0]
        box_attn = self.store.compute_box_attention_ratio(resolved_regions)
        return image, {"box_attention_ratio": box_attn}
