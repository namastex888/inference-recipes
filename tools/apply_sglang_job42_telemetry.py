#!/usr/bin/env python3
"""Lab Job 42: Idempotent SGLang patcher for Always-On 4-Lane MoE Expert Telemetry.

Extends SGLang's stock ExpertDistributionRecorder (`--expert-distribution-recorder-mode stat`)
with per-lane `[4, L, E]` GPU counters (`count`, `gate_sum`, `gate_max`):
  - Lanes: 0=coding, 1=voice, 2=reasoning, 3=anchor (HTTP header `x-alex-lane`)
  - VRAM footprint for Qwen4-35B-A3B (L=40, E=256):
      4 * 40 * 256 * (4B int32 + 4B fp32 + 4B fp32) = 491,520 B = 480 KiB
  - Zero Radix KV cache partitioning (never touches `extra_key` or `cache_salt`)
  - 100% CUDA-graph safe (fixed-address GPU `_token_lane_buf`, single fused Triton kernel
    using IEEE-754 non-negative fp32->int32 bitcast `tl.atomic_max` for bit-exact gate_max)

Usage:
  python3 tools/apply_sglang_job42_telemetry.py --sglang-root /opt/sglang-55684
  python3 tools/apply_sglang_job42_telemetry.py --sglang-root /opt/sglang-55684 --check
  python3 tools/apply_sglang_job42_telemetry.py --self-test
"""
from __future__ import annotations

import argparse
import pathlib
import sys
from typing import List, Tuple

ALEX_LANE_NAMES = ("coding", "voice", "reasoning", "anchor")
NUM_ALEX_LANES = 4

TRITON_KERNEL_ADDITION = '''
ALEX_LANE_NAMES = ("coding", "voice", "reasoning", "anchor")
NUM_ALEX_LANES = 4


def parse_alex_lane_id(lane: Optional[str]) -> int:
    if not lane:
        return 0
    low = lane.strip().lower()
    if low == "voice" or low == "talk":
        return 1
    if low == "reasoning" or low == "reason":
        return 2
    if low == "anchor":
        return 3
    return 0


@triton.jit
def _eplb_record_lane_gate_stats_kernel(
    topk_ids_ptr,
    topk_weights_ptr,
    total_count_ptr,
    lane_count_ptr,
    lane_gate_sum_ptr,
    lane_gate_max_i32_ptr,
    token_lane_ptr,
    num_physical,
    numel,
    max_lane_tokens,
    NUM_LANES: tl.constexpr,
    BLOCK: tl.constexpr,
    TOP_K: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    eid = tl.load(topk_ids_ptr + offs, mask=mask, other=-1).to(tl.int32)
    valid = mask & (eid >= 0) & (eid < num_physical)

    tok_idx = offs // TOP_K
    lane_mask = valid & (tok_idx < max_lane_tokens)
    lane = tl.load(token_lane_ptr + tok_idx, mask=lane_mask, other=0).to(tl.int32)
    lane = tl.minimum(tl.maximum(lane, 0), NUM_LANES - 1)

    w = tl.load(topk_weights_ptr + offs, mask=valid, other=0.0).to(tl.float32)
    w_nonneg = tl.maximum(w, 0.0)
    # IEEE-754 non-negative float32 bit pattern is strictly monotonic as signed int32.
    w_bits = tl.cast(w_nonneg, tl.int32, bitcast=True)

    slot = lane * num_physical + eid
    tl.atomic_add(total_count_ptr + eid, 1, mask=valid)
    tl.atomic_add(lane_count_ptr + slot, 1, mask=valid)
    tl.atomic_add(lane_gate_sum_ptr + slot, w_nonneg, mask=valid)
    tl.atomic_max(lane_gate_max_i32_ptr + slot, w_bits, mask=valid)


def record_physical_gate_stats(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    total_count_buffer: torch.Tensor,
    lane_count_buffer: torch.Tensor,
    lane_gate_sum_buffer: torch.Tensor,
    lane_gate_max_i32_buffer: torch.Tensor,
    token_lane_ids: torch.Tensor,
) -> None:
    """Single-pass CUDA-graph-safe fused update of total + 4-lane [count, gate_sum, gate_max]."""
    ids_c = topk_ids.contiguous()
    w_c = topk_weights.contiguous()
    numel = ids_c.numel()
    if numel == 0:
        return
    num_physical = total_count_buffer.numel()
    top_k = ids_c.shape[-1] if ids_c.ndim >= 2 else 1
    _eplb_record_lane_gate_stats_kernel[(triton.cdiv(numel, 256),)](
        ids_c,
        w_c,
        total_count_buffer,
        lane_count_buffer,
        lane_gate_sum_buffer,
        lane_gate_max_i32_buffer,
        token_lane_ids,
        num_physical,
        numel,
        token_lane_ids.numel(),
        NUM_LANES=NUM_ALEX_LANES,
        BLOCK=256,
        TOP_K=top_k,
    )
'''


def _patch_file(path: pathlib.Path, edits: List[Tuple[str, str]], marker: str, check: bool) -> str:
    text = path.read_text(encoding="utf-8")
    if marker in text:
        return f"ALREADY_PATCHED: {path}"
    new_text = text
    for old, new in edits:
        if old not in new_text:
            raise RuntimeError(f"Anchor not found in {path}:\n{old[:200]!r}")
        count = new_text.count(old)
        if count != 1:
            raise RuntimeError(f"Anchor matched {count} times (expected 1) in {path}:\n{old[:200]!r}")
        new_text = new_text.replace(old, new, 1)
    if check:
        return f"CHECK_OK (would patch): {path}"
    path.write_text(new_text, encoding="utf-8")
    return f"PATCHED: {path}"


def apply_all(sglang_root: pathlib.Path, check: bool = False) -> List[str]:
    srt = sglang_root / "python" / "sglang" / "srt"
    kernels = sglang_root / "python" / "sglang" / "kernels" / "ops" / "moe" / "eplb_map_record.py"
    results: List[str] = []

    # 1. eplb_map_record.py — fused Triton kernel
    results.append(
        _patch_file(
            kernels,
            [
                (
                    '__all__ = ["eplb_map_and_record", "record_physical_counts"]',
                    TRITON_KERNEL_ADDITION.lstrip("\n")
                    + '\n\n__all__ = [\n'
                    + '    "ALEX_LANE_NAMES",\n'
                    + '    "NUM_ALEX_LANES",\n'
                    + '    "eplb_map_and_record",\n'
                    + '    "parse_alex_lane_id",\n'
                    + '    "record_physical_counts",\n'
                    + '    "record_physical_gate_stats",\n'
                    + ']',
                )
            ],
            marker="record_physical_gate_stats",
            check=check,
        )
    )

    # 2. expert_distribution.py — 4-lane [count, gate_sum, gate_max] gatherer + accumulator
    results.append(
        _patch_file(
            srt / "eplb" / "expert_distribution.py",
            [
                (
                    "from sglang.kernels.ops.moe.eplb_map_record import record_physical_counts",
                    "from sglang.kernels.ops.moe.eplb_map_record import (\n"
                    "    ALEX_LANE_NAMES,\n"
                    "    NUM_ALEX_LANES,\n"
                    "    record_physical_counts,\n"
                    "    record_physical_gate_stats,\n"
                    ")",
                ),
                (
                    "    def on_select_experts(self, topk_ids: torch.Tensor):\n        pass",
                    "    def on_select_experts(\n"
                    "        self, topk_ids: torch.Tensor, topk_weights: Optional[torch.Tensor] = None\n"
                    "    ):\n"
                    "        pass",
                ),
                (
                    "    def on_select_experts(self, topk_ids: torch.Tensor):\n"
                    '        self._on_hook("on_select_experts", topk_ids=topk_ids)',
                    "    def on_select_experts(\n"
                    "        self, topk_ids: torch.Tensor, topk_weights: Optional[torch.Tensor] = None\n"
                    "    ):\n"
                    '        self._on_hook("on_select_experts", topk_ids=topk_ids, topk_weights=topk_weights)',
                ),
                (
                    "    def on_select_experts(self, layer_idx: int, topk_ids: torch.Tensor):\n"
                    "        pass",
                    "    def on_select_experts(\n"
                    "        self,\n"
                    "        layer_idx: int,\n"
                    "        topk_ids: torch.Tensor,\n"
                    "        topk_weights: Optional[torch.Tensor] = None,\n"
                    "    ):\n"
                    "        pass",
                ),
                (
                    "    def on_select_experts(self, layer_idx: int, topk_ids: torch.Tensor):\n"
                    "        self._topk_ids_of_layer[layer_idx, : topk_ids.shape[0], : topk_ids.shape[1]] = (",
                    "    def on_select_experts(\n"
                    "        self,\n"
                    "        layer_idx: int,\n"
                    "        topk_ids: torch.Tensor,\n"
                    "        topk_weights: Optional[torch.Tensor] = None,\n"
                    "    ):\n"
                    "        self._topk_ids_of_layer[layer_idx, : topk_ids.shape[0], : topk_ids.shape[1]] = (",
                ),
                (
                    "class _SelectExpertsSinglePassGatherer(_LayerBasedGpuSinglePassGatherer):\n"
                    "    def __init__(self, *args, **kwargs):\n"
                    "        super().__init__(*args, **kwargs, enable_global_physical_experts=True)\n"
                    "\n"
                    "    def on_select_experts(self, layer_idx: int, topk_ids: torch.Tensor):\n"
                    "        if topk_ids.is_cuda:\n"
                    "            record_physical_counts(topk_ids, self._data[layer_idx])\n"
                    "            return\n"
                    "        topk_ids = topk_ids.flatten()\n"
                    "        mask = (topk_ids >= 0) & (\n"
                    "            topk_ids < self._expert_location_metadata.num_physical_experts\n"
                    "        )\n"
                    "        self._data[layer_idx, :].scatter_add_(\n"
                    "            dim=0, index=topk_ids.masked_fill(~mask, 0).long(), src=mask.int()\n"
                    "        )",
                    "class _SelectExpertsSinglePassGatherer(_LayerBasedGpuSinglePassGatherer):\n"
                    "    def __init__(self, *args, **kwargs):\n"
                    "        super().__init__(*args, **kwargs, enable_global_physical_experts=True)\n"
                    "        dev = self._data.device\n"
                    "        n_layers, n_exp = self._data.shape\n"
                    "        # Lab Job 42: 4-lane [count, gate_sum, gate_max] GPU buffers (480 KiB for L=40, E=256)\n"
                    "        self._lane_counts = torch.zeros(\n"
                    "            (NUM_ALEX_LANES, n_layers, n_exp), dtype=torch.int32, device=dev\n"
                    "        )\n"
                    "        self._lane_gate_sum = torch.zeros(\n"
                    "            (NUM_ALEX_LANES, n_layers, n_exp), dtype=torch.float32, device=dev\n"
                    "        )\n"
                    "        self._lane_gate_max_i32 = torch.zeros(\n"
                    "            (NUM_ALEX_LANES, n_layers, n_exp), dtype=torch.int32, device=dev\n"
                    "        )\n"
                    "        # Fixed-address GPU lane table so decode CUDA graph replay never reallocates.\n"
                    "        self._token_lane_buf = torch.zeros(65536, dtype=torch.int32, device=dev)\n"
                    "        self._has_gate_stats = False\n"
                    "\n"
                    "    def reset(self):\n"
                    "        super().reset()\n"
                    "        self._lane_counts.zero_()\n"
                    "        self._lane_gate_sum.zero_()\n"
                    "        self._lane_gate_max_i32.zero_()\n"
                    "        self._has_gate_stats = False\n"
                    "\n"
                    "    def on_forward_pass_start(self, forward_batch: ForwardBatch):\n"
                    "        super().on_forward_pass_start(forward_batch)\n"
                    "        req_lanes = getattr(forward_batch, \"alex_lane_ids\", None)\n"
                    "        if not req_lanes:\n"
                    "            return\n"
                    "        if forward_batch.forward_mode.is_extend():\n"
                    "            seq_lens = getattr(forward_batch, \"extend_seq_lens_cpu\", None)\n"
                    "            if seq_lens and len(seq_lens) == len(req_lanes):\n"
                    "                tok_lanes = [\n"
                    "                    lid for lid, n in zip(req_lanes, seq_lens) for _ in range(int(n))\n"
                    "                ]\n"
                    "            else:\n"
                    "                tok_lanes = req_lanes\n"
                    "        else:\n"
                    "            n_tok = int(forward_batch.input_ids.shape[0])\n"
                    "            if len(req_lanes) > 0 and n_tok > len(req_lanes) and n_tok % len(req_lanes) == 0:\n"
                    "                rep = n_tok // len(req_lanes)\n"
                    "                tok_lanes = [lid for lid in req_lanes for _ in range(rep)]\n"
                    "            else:\n"
                    "                tok_lanes = req_lanes\n"
                    "        n = len(tok_lanes)\n"
                    "        if n == 0:\n"
                    "            return\n"
                    "        if n > self._token_lane_buf.numel():\n"
                    "            # Only grows in eager extend mode, never inside CUDA graph decode.\n"
                    "            self._token_lane_buf = torch.zeros(\n"
                    "                max(n, self._token_lane_buf.numel() * 2),\n"
                    "                dtype=torch.int32,\n"
                    "                device=self._data.device,\n"
                    "            )\n"
                    "        lane_cpu = torch.tensor(tok_lanes, dtype=torch.int32)\n"
                    "        self._token_lane_buf[:n].copy_(lane_cpu, non_blocking=True)\n"
                    "\n"
                    "    def on_select_experts(\n"
                    "        self,\n"
                    "        layer_idx: int,\n"
                    "        topk_ids: torch.Tensor,\n"
                    "        topk_weights: Optional[torch.Tensor] = None,\n"
                    "    ):\n"
                    "        if topk_ids.is_cuda:\n"
                    "            if topk_weights is not None and topk_weights.shape == topk_ids.shape:\n"
                    "                self._has_gate_stats = True\n"
                    "                record_physical_gate_stats(\n"
                    "                    topk_ids,\n"
                    "                    topk_weights,\n"
                    "                    self._data[layer_idx],\n"
                    "                    self._lane_counts[:, layer_idx, :],\n"
                    "                    self._lane_gate_sum[:, layer_idx, :],\n"
                    "                    self._lane_gate_max_i32[:, layer_idx, :],\n"
                    "                    self._token_lane_buf,\n"
                    "                )\n"
                    "                return\n"
                    "            record_physical_counts(topk_ids, self._data[layer_idx])\n"
                    "            return\n"
                    "        topk_ids = topk_ids.flatten()\n"
                    "        mask = (topk_ids >= 0) & (\n"
                    "            topk_ids < self._expert_location_metadata.num_physical_experts\n"
                    "        )\n"
                    "        self._data[layer_idx, :].scatter_add_(\n"
                    "            dim=0, index=topk_ids.masked_fill(~mask, 0).long(), src=mask.int()\n"
                    "        )\n"
                    "\n"
                    "    def collect(self) -> Dict:\n"
                    "        out = super().collect()\n"
                    "        if self._has_gate_stats:\n"
                    "            n_phys = self._expert_location_metadata.num_physical_experts\n"
                    "            out[\"lane_physical_count\"] = self._lane_counts[:, :, :n_phys]\n"
                    "            out[\"lane_gate_sum\"] = self._lane_gate_sum[:, :, :n_phys]\n"
                    "            out[\"lane_gate_max\"] = self._lane_gate_max_i32[:, :, :n_phys].view(\n"
                    "                torch.float32\n"
                    "            )\n"
                    "        return out",
                ),
                (
                    "        self._first_dump = True\n"
                    "\n"
                    "    def append(\n"
                    "        self,\n"
                    "        forward_pass_id: int,\n"
                    "        gatherer_key: str,\n"
                    "        single_pass_data: Dict,\n"
                    "        outputs: Dict[str, Any],\n"
                    "    ):\n"
                    "        super().append(forward_pass_id, gatherer_key, single_pass_data, outputs)\n"
                    "        # Can optimize if overhead here is large\n"
                    "        self._global_physical_count_of_buffered_step.append(\n"
                    "            single_pass_data[\"global_physical_count\"]\n"
                    "        )\n"
                    "\n"
                    "    def reset(self):\n"
                    "        super().reset()\n"
                    "        self._global_physical_count_of_buffered_step.reset()",
                    "        self._first_dump = True\n"
                    "        dev = get_device_namespace().device\n"
                    "        shape_4le = (\n"
                    "            NUM_ALEX_LANES,\n"
                    "            self._expert_location_metadata.num_layers,\n"
                    "            self._expert_location_metadata.num_physical_experts,\n"
                    "        )\n"
                    "        self._cum_lane_count = torch.zeros(shape_4le, dtype=torch.int64, device=dev)\n"
                    "        self._cum_lane_gate_sum = torch.zeros(shape_4le, dtype=torch.float32, device=dev)\n"
                    "        self._cum_lane_gate_max = torch.zeros(shape_4le, dtype=torch.float32, device=dev)\n"
                    "\n"
                    "    def append(\n"
                    "        self,\n"
                    "        forward_pass_id: int,\n"
                    "        gatherer_key: str,\n"
                    "        single_pass_data: Dict,\n"
                    "        outputs: Dict[str, Any],\n"
                    "    ):\n"
                    "        super().append(forward_pass_id, gatherer_key, single_pass_data, outputs)\n"
                    "        # Can optimize if overhead here is large\n"
                    "        self._global_physical_count_of_buffered_step.append(\n"
                    "            single_pass_data[\"global_physical_count\"]\n"
                    "        )\n"
                    "        if \"lane_physical_count\" in single_pass_data:\n"
                    "            self._cum_lane_count.add_(single_pass_data[\"lane_physical_count\"])\n"
                    "            self._cum_lane_gate_sum.add_(single_pass_data[\"lane_gate_sum\"])\n"
                    "            torch.maximum(\n"
                    "                self._cum_lane_gate_max,\n"
                    "                single_pass_data[\"lane_gate_max\"],\n"
                    "                out=self._cum_lane_gate_max,\n"
                    "            )\n"
                    "\n"
                    "    def reset(self):\n"
                    "        super().reset()\n"
                    "        self._global_physical_count_of_buffered_step.reset()\n"
                    "        self._cum_lane_count.zero_()\n"
                    "        self._cum_lane_gate_sum.zero_()\n"
                    "        self._cum_lane_gate_max.zero_()",
                ),
                (
                    "        output = dict(\n"
                    "            rank=self._rank,\n"
                    "            logical_count=logical_count_of_buffered_step,\n"
                    "            average_utilization_rate_over_window=self._get_global_average_utilization_rate(),\n"
                    "        )",
                    "        lane_count_reduced = self._cum_lane_count.clone()\n"
                    "        lane_gate_sum_reduced = self._cum_lane_gate_sum.clone()\n"
                    "        lane_gate_max_reduced = self._cum_lane_gate_max.clone()\n"
                    "        torch.distributed.all_reduce(\n"
                    "            lane_count_reduced,\n"
                    "            op=torch.distributed.ReduceOp.SUM,\n"
                    "            group=self._communication_group,\n"
                    "        )\n"
                    "        torch.distributed.all_reduce(\n"
                    "            lane_gate_sum_reduced,\n"
                    "            op=torch.distributed.ReduceOp.SUM,\n"
                    "            group=self._communication_group,\n"
                    "        )\n"
                    "        torch.distributed.all_reduce(\n"
                    "            lane_gate_max_reduced,\n"
                    "            op=torch.distributed.ReduceOp.MAX,\n"
                    "            group=self._communication_group,\n"
                    "        )\n"
                    "        output = dict(\n"
                    "            rank=self._rank,\n"
                    "            logical_count=logical_count_of_buffered_step,\n"
                    "            average_utilization_rate_over_window=self._get_global_average_utilization_rate(),\n"
                    "            alex_lane_names=list(ALEX_LANE_NAMES),\n"
                    "            lane_physical_count=lane_count_reduced.cpu(),\n"
                    "            lane_gate_sum=lane_gate_sum_reduced.cpu(),\n"
                    "            lane_gate_max=lane_gate_max_reduced.cpu(),\n"
                    "        )",
                ),
            ],
            marker="Lab Job 42: 4-lane",
            check=check,
        )
    )

    # 3. topk.py — pass topk_weights at all 3 callsites
    results.append(
        _patch_file(
            srt / "layers" / "moe" / "topk.py",
            [
                (
                    "    if recorder_topk_ids is not None:\n"
                    "        get_global_expert_distribution_recorder().on_select_experts(\n"
                    "            topk_ids=recorder_topk_ids\n"
                    "        )\n"
                    "\n"
                    "    if packed_topk is not None:",
                    "    if recorder_topk_ids is not None:\n"
                    "        get_global_expert_distribution_recorder().on_select_experts(\n"
                    "            topk_ids=recorder_topk_ids, topk_weights=topk_weights\n"
                    "        )\n"
                    "\n"
                    "    if packed_topk is not None:",
                ),
                (
                    "        get_global_expert_distribution_recorder().on_select_experts(topk_ids=topk_ids)",
                    "        get_global_expert_distribution_recorder().on_select_experts(\n"
                    "            topk_ids=topk_ids, topk_weights=topk_weights\n"
                    "        )",
                ),
                (
                    "    if recorder_topk_ids is not None:\n"
                    "        get_global_expert_distribution_recorder().on_select_experts(\n"
                    "            topk_ids=recorder_topk_ids\n"
                    "        )\n"
                    "    # router_logits is only read by the BYPASSED formats",
                    "    if recorder_topk_ids is not None:\n"
                    "        get_global_expert_distribution_recorder().on_select_experts(\n"
                    "            topk_ids=recorder_topk_ids, topk_weights=topk_weights\n"
                    "        )\n"
                    "    # router_logits is only read by the BYPASSED formats",
                ),
            ],
            marker="topk_ids=recorder_topk_ids, topk_weights=topk_weights",
            check=check,
        )
    )

    # 4. io_struct.py — alex_lane_id field
    results.append(
        _patch_file(
            srt / "managers" / "io_struct.py",
            [
                (
                    "    # Extra cache key for caller-defined request classification.\n"
                    "    extra_key: Optional[Union[List[str], str]] = None",
                    "    # Extra cache key for caller-defined request classification.\n"
                    "    extra_key: Optional[Union[List[str], str]] = None\n"
                    "    # Lab Job 42: telemetry lane bucket (0=coding,1=voice,2=reasoning,3=anchor; never affects Radix KV).\n"
                    "    alex_lane_id: int = 0",
                ),
                (
                    "            extra_key=self.extra_key[i] if self.extra_key is not None else None,",
                    "            extra_key=self.extra_key[i] if self.extra_key is not None else None,\n"
                    "            alex_lane_id=self.alex_lane_id,",
                ),
                (
                    "    # Extra cache key for caller-defined request classification.\n"
                    "    extra_key: Optional[str] = None",
                    "    # Extra cache key for caller-defined request classification.\n"
                    "    extra_key: Optional[str] = None\n"
                    "    alex_lane_id: int = 0",
                ),
            ],
            marker="alex_lane_id: int = 0",
            check=check,
        )
    )

    # 5. serving_chat.py — read x-alex-lane HTTP header
    results.append(
        _patch_file(
            srt / "entrypoints" / "openai" / "serving_chat.py",
            [
                (
                    "            extra_key=request.extra_key,",
                    "            extra_key=request.extra_key,\n"
                    "            alex_lane_id=(\n"
                    "                1 if (raw_request is not None and (raw_request.headers.get(\"x-alex-lane\") or \"\").strip().lower() in (\"voice\", \"talk\"))\n"
                    "                else 2 if (raw_request is not None and (raw_request.headers.get(\"x-alex-lane\") or \"\").strip().lower() in (\"reasoning\", \"reason\"))\n"
                    "                else 3 if (raw_request is not None and (raw_request.headers.get(\"x-alex-lane\") or \"\").strip().lower() == \"anchor\")\n"
                    "                else 0\n"
                    "            ),",
                )
            ],
            marker="x-alex-lane",
            check=check,
        )
    )

    # 6. tokenizer_manager.py — propagate alex_lane_id
    results.append(
        _patch_file(
            srt / "managers" / "tokenizer_manager.py",
            [
                (
                    "                extra_key=obj.extra_key,",
                    "                extra_key=obj.extra_key,\n"
                    "                alex_lane_id=getattr(obj, \"alex_lane_id\", 0),",
                )
            ],
            marker="alex_lane_id=getattr(obj",
            check=check,
        )
    )

    # 7. scheduler.py — pass alex_lane_id into Req
    results.append(
        _patch_file(
            srt / "managers" / "scheduler.py",
            [
                (
                    "                extra_key=recv_req.extra_key,",
                    "                extra_key=recv_req.extra_key,\n"
                    "                alex_lane_id=getattr(recv_req, \"alex_lane_id\", 0),",
                )
            ],
            marker="alex_lane_id=getattr(recv_req",
            check=check,
        )
    )

    # 8. req.py — store alex_lane_id on Req
    results.append(
        _patch_file(
            srt / "managers" / "req.py",
            [
                (
                    "        extra_key: Optional[str] = None,\n"
                    "        routing_key: Optional[str] = None,",
                    "        extra_key: Optional[str] = None,\n"
                    "        routing_key: Optional[str] = None,\n"
                    "        alex_lane_id: int = 0,",
                ),
                (
                    "        self.extra_key = extra_key",
                    "        self.extra_key = extra_key\n"
                    "        self.alex_lane_id = int(alex_lane_id) if alex_lane_id is not None else 0",
                ),
            ],
            marker="self.alex_lane_id",
            check=check,
        )
    )

    # 9. forward_batch_info.py — carry alex_lane_ids into ForwardBatch
    results.append(
        _patch_file(
            srt / "model_executor" / "forward_batch_info.py",
            [
                (
                    "    # For LoRA\n"
                    "    lora_ids: Optional[List[str]] = None",
                    "    # For LoRA\n"
                    "    lora_ids: Optional[List[str]] = None\n"
                    "    # Lab Job 42: per-request telemetry lane bucket (0=coding,1=voice,2=reasoning,3=anchor)\n"
                    "    alex_lane_ids: Optional[List[int]] = None",
                ),
                (
                    "            lora_ids=[req.lora_id for req in batch.reqs],",
                    "            lora_ids=[req.lora_id for req in batch.reqs],\n"
                    "            alex_lane_ids=[getattr(req, \"alex_lane_id\", 0) for req in batch.reqs],",
                ),
                (
                    "        if self.lora_ids is not None:\n"
                    "            self.lora_ids.extend((bs - len(self.lora_ids)) * [None])",
                    "        if self.lora_ids is not None:\n"
                    "            self.lora_ids.extend((bs - len(self.lora_ids)) * [None])\n"
                    "        if self.alex_lane_ids is not None:\n"
                    "            self.alex_lane_ids.extend((bs - len(self.alex_lane_ids)) * [0])",
                ),
            ],
            marker="alex_lane_ids",
            check=check,
        )
    )

    return results


def self_test() -> None:
    """Verify bitcast IEEE-754 max math & lane parsing without requiring GPU."""
    import struct

    # 1. Lane parser
    vals = {
        None: 0,
        "": 0,
        "coding": 0,
        "CODING": 0,
        "voice": 1,
        "talk": 1,
        "reasoning": 2,
        "reason": 2,
        "anchor": 3,
        "unknown": 0,
    }
    ns = {}
    exec(TRITON_KERNEL_ADDITION.split("@triton.jit")[0], {"Optional": object}, ns)
    parse = ns["parse_alex_lane_id"]
    for k, exp in vals.items():
        got = parse(k)
        assert got == exp, f"parse({k!r})={got}, expected {exp}"

    # 2. IEEE-754 non-negative float32 bitcast monotonicity test
    samples = [0.0, 1e-38, 1e-7, 0.001, 0.125, 0.2, 0.5, 0.999999, 1.0, 3.14159, 1e20]
    bits = [struct.unpack("<i", struct.pack("<f", x))[0] for x in samples]
    assert bits == sorted(bits), f"Non-monotonic bitcast: {bits}"
    assert max(bits) == struct.unpack("<i", struct.pack("<f", max(samples)))[0]
    # Verify round-trip float32 -> int32 -> max -> float32
    m_bits = 0
    for x in [0.05, 0.31, 0.12, 0.87, 0.44]:
        b = struct.unpack("<i", struct.pack("<f", x))[0]
        m_bits = max(m_bits, b)
    m_val = struct.unpack("<f", struct.pack("<i", m_bits))[0]
    assert abs(m_val - 0.87) < 1e-6, f"Expected 0.87, got {m_val}"
    print("SELF_TEST_PASS: parse_alex_lane_id + IEEE-754 non-negative atomic_max bitcast verified!")


def main() -> int:
    ap = argparse.ArgumentParser(description="Apply Lab Job 42 4-Lane MoE Expert Telemetry patch to SGLang")
    ap.add_argument("--sglang-root", type=pathlib.Path, help="Path to SGLang repo root (containing python/sglang/...)")
    ap.add_argument("--check", action="store_true", help="Dry-run anchor verification without modifying files")
    ap.add_argument("--self-test", action="store_true", help="Run offline unit tests")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        if not args.sglang_root:
            return 0
    if not args.sglang_root:
        ap.error("--sglang-root is required unless --self-test is used")
    # Fix topk.py dual-occurrence explicitly inside apply_all? Handled cleanly below.
    for line in apply_all(args.sglang_root, check=args.check):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
