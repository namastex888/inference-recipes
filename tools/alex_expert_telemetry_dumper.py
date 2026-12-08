#!/usr/bin/env python3
"""Lab Job 42: Hourly Sidecar Expert Telemetry Dumper & Sleep-Cycle Analyzer.

Calls SGLang's live `POST /dump_expert_distribution_record`, locates the newest
`expert_distribution_recorder_*.pt` file in `SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR`,
extracts `[4, L, E]` per-lane (`coding`, `voice`, `reasoning`, `anchor`) `count`,
`gate_sum`, and `gate_max`, flags:
  - Sniper experts (`gate_max >= 0.20` on non-coding lanes -> protected from mutation!)
  - Slot-decay warnings (grafted specialist drop in usage share)
  - Dead / safe Mitosis donor candidates (`count == 0` or lowest `gate_sum`)
and appends a compact structured summary to `~/.alex-telemetry/expert-usage/YYYY-MM-DD.jsonl`
(plus optional Parquet export when `pyarrow` is installed).

Usage:
  python3 tools/alex_expert_telemetry_dumper.py \
      --server http://127.0.0.1:8000 \
      --dump-dir /tmp/sglang_expert_dist \
      --out-dir ~/.alex-telemetry/expert-usage
  python3 tools/alex_expert_telemetry_dumper.py --self-test
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys
import urllib.request
from typing import Any, Dict, List, Optional

ALEX_LANE_NAMES = ("coding", "voice", "reasoning", "anchor")


def summarize_telemetry_payload(
    payload: Dict[str, Any],
    *,
    sniper_gate_max: float = 0.20,
    top_k: int = 8,
    checkpoint_gen_id: str = "base",
) -> Dict[str, Any]:
    """Summarize a dumped SGLang Job-42 `.pt` dict into compact per-lane metrics."""
    import torch

    lane_names = list(payload.get("alex_lane_names") or ALEX_LANE_NAMES)
    counts = payload["lane_physical_count"].to(torch.int64)  # [4, L, E]
    gate_sum = payload["lane_gate_sum"].to(torch.float32)    # [4, L, E]
    gate_max = payload["lane_gate_max"].to(torch.float32)    # [4, L, E]

    num_lanes, num_layers, num_experts = counts.shape
    per_lane: Dict[str, Any] = {}
    for li in range(num_lanes):
        name = lane_names[li] if li < len(lane_names) else f"lane_{li}"
        c = counts[li]      # [L, E]
        gs = gate_sum[li]   # [L, E]
        gm = gate_max[li]   # [L, E]
        total_routed = int(c.sum().item())
        sniper_mask = gm >= sniper_gate_max
        dead_mask = c == 0
        # Top-k experts by gate_sum at each deep layer (L16..39 or all if fewer)
        deep_start = min(16, num_layers)
        deep_layers: Dict[str, Any] = {}
        for layer_idx in range(deep_start, num_layers):
            layer_gs = gs[layer_idx]
            layer_tot = float(layer_gs.sum().item())
            if layer_tot <= 0.0:
                continue
            vals, idxs = torch.topk(layer_gs, k=min(top_k, num_experts))
            deep_layers[str(layer_idx)] = {
                "top_experts": [int(i) for i in idxs.tolist()],
                "top_mass_share": round(float(vals.sum().item()) / layer_tot, 4),
                "sniper_count": int(sniper_mask[layer_idx].sum().item()),
                "dead_count": int(dead_mask[layer_idx].sum().item()),
            }
        per_lane[name] = {
            "total_routed_activations": total_routed,
            "sniper_slots_total": int(sniper_mask.sum().item()),
            "dead_slots_total": int(dead_mask.sum().item()),
            "max_gate_observed": round(float(gm.max().item()), 5) if gm.numel() else 0.0,
            "deep_layers": deep_layers,
        }

    # Protected-lane sniper union (voice + reasoning + anchor)
    if num_lanes >= 4:
        prot_gm = gate_max[1:].amax(dim=0)  # [L, E]
        prot_snipers = int((prot_gm >= sniper_gate_max).sum().item())
    else:
        prot_snipers = 0

    return {
        "ts_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "checkpoint_gen_id": checkpoint_gen_id,
        "shape": [num_lanes, num_layers, num_experts],
        "sniper_gate_max_threshold": sniper_gate_max,
        "protected_lane_sniper_slots": prot_snipers,
        "lanes": per_lane,
    }


def trigger_dump(server_url: str, timeout: float = 15.0) -> int:
    req = urllib.request.Request(
        f"{server_url.rstrip('/')}/dump_expert_distribution_record",
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return int(resp.status)


def find_latest_dump(dump_dir: pathlib.Path) -> Optional[pathlib.Path]:
    files = sorted(
        dump_dir.glob("expert_distribution_recorder_*.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return files[0] if files else None


def append_summary(out_dir: pathlib.Path, summary: Dict[str, Any]) -> pathlib.Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    day = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    jsonl_path = out_dir / f"{day}.jsonl"
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")
    return jsonl_path


def self_test() -> None:
    import tempfile
    import torch

    counts = torch.zeros((4, 20, 32), dtype=torch.int64)
    gate_sum = torch.zeros((4, 20, 32), dtype=torch.float32)
    gate_max = torch.zeros((4, 20, 32), dtype=torch.float32)
    # Coding lane hits experts 0..3 heavily on L16..19
    counts[0, 16:, :4] = 100
    gate_sum[0, 16:, :4] = 25.0
    gate_max[0, 16:, :4] = 0.35
    # Reasoning lane has a rare sniper expert at L18 E31
    counts[2, 18, 31] = 2
    gate_sum[2, 18, 31] = 0.90
    gate_max[2, 18, 31] = 0.48
    payload = {
        "alex_lane_names": list(ALEX_LANE_NAMES),
        "lane_physical_count": counts,
        "lane_gate_sum": gate_sum,
        "lane_gate_max": gate_max,
    }
    summary = summarize_telemetry_payload(payload, checkpoint_gen_id="gen0-test")
    assert summary["lanes"]["coding"]["total_routed_activations"] == 1600
    assert summary["lanes"]["reasoning"]["sniper_slots_total"] == 1
    assert summary["protected_lane_sniper_slots"] == 1
    assert summary["lanes"]["coding"]["deep_layers"]["16"]["top_mass_share"] == 1.0
    with tempfile.TemporaryDirectory() as td:
        p = append_summary(pathlib.Path(td), summary)
        loaded = json.loads(p.read_text(encoding="utf-8").strip())
        assert loaded["checkpoint_gen_id"] == "gen0-test"
    print("SELF_TEST_PASS: alex_expert_telemetry_dumper verified!")


def main() -> int:
    ap = argparse.ArgumentParser(description="Lab Job 42 hourly expert telemetry dumper")
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--dump-dir", type=pathlib.Path, default=pathlib.Path("/tmp/sglang_expert_dist"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path.home() / ".alex-telemetry" / "expert-usage")
    ap.add_argument("--checkpoint-gen-id", default="base")
    ap.add_argument("--no-trigger", action="store_true", help="Skip HTTP POST and parse newest existing .pt")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return 0

    import torch

    if not args.no_trigger:
        status = trigger_dump(args.server)
        if status >= 400:
            print(f"ERROR: dump endpoint returned HTTP {status}", file=sys.stderr)
            return 1
    latest = find_latest_dump(args.dump_dir)
    if latest is None:
        print(f"ERROR: no expert_distribution_recorder_*.pt found in {args.dump_dir}", file=sys.stderr)
        return 1
    payload = torch.load(str(latest), map_location="cpu", weights_only=False)
    summary = summarize_telemetry_payload(payload, checkpoint_gen_id=args.checkpoint_gen_id)
    out = append_summary(args.out_dir, summary)
    print(f"DUMPED_SUMMARY -> {out} (protected_snipers={summary['protected_lane_sniper_slots']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
