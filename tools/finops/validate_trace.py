#!/usr/bin/env python3
"""Zero-dependency validator, privacy scrubber, and RLVR reward verifier for finops_trace_v1 JSONL.

Usage:
  python3 tools/finops/validate_trace.py tools/finops/seed_traces_2026_12_05.jsonl
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

REQUIRED_TOP_KEYS = {
    "trace_id",
    "schema_version",
    "timestamp_utc",
    "agent_model",
    "route_id",
    "autonomy_tier",
    "state_snapshot",
    "tool_calls",
    "reasoning_summary",
    "decision",
    "approval",
    "verified_outcome",
}

VALID_ROUTES = {
    "route_degraded_gpu_reap",
    "route_live_spot_arbitrage",
    "route_engine_and_packing",
    "route_idle_rightsizing",
    "route_carbon_efficiency",
    "route_tier_routing_hygiene",
}

VALID_APPROVAL_STATES = {
    "auto_within_guardrail",
    "passkey_approved",
    "passkey_rejected",
    "human_approved",
    "human_rejected",
    "observe_only",
}

FORBIDDEN_REGEXES: list[tuple[str, re.Pattern[str]]] = [
    ("ipv4_address", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")),
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("secret_token", re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|tskey-[A-Za-z0-9_-]{12,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b")),
]

TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*")
HOST_HASH_SALT = "alexandria-finops-privacy-v1:"
# Salted SHA-256 prefixes (24 hex chars) of private host aliases (zero cleartext hostnames in public code)
HASHED_PRIVATE_HOST_ALIASES: set[str] = {
    "f391e855ae4d9385bb58a4a8",
    "e6a2e8ffeaae54d281828718",
    "d4acb3c9e91e9c26cac1d087",
    "1da867074161f8d1223daaf7",
    "571c458c06f7413447db0229",
    "0122bf80c45ec0eff5e1010e",
    "bb29c39300166d17b154667d",
    "8829018ad93cfa196b657ec5",
    "ba340f43025bcc2039d07ae9",
}


def find_hashed_private_host_aliases(raw_line: str) -> list[str]:
    hits: list[str] = []
    for match in TOKEN_RE.finditer(raw_line):
        raw_tok = match.group(0).lower()
        candidates = {raw_tok}
        parts = re.split(r"[-_]", raw_tok)
        if len(parts) > 1:
            candidates.update(parts)
            for i in range(len(parts) - 1):
                candidates.add(f"{parts[i]}-{parts[i+1]}")
                candidates.add(f"{parts[i]}_{parts[i+1]}")
        for tok in candidates:
            digest = hashlib.sha256((HOST_HASH_SALT + tok).encode("utf-8")).hexdigest()[:24]
            if digest in HASHED_PRIVATE_HOST_ALIASES:
                hits.append("privacy_leak_private_host_alias")
                return hits
    return hits

FORBIDDEN_KEYS = {
    "prompt",
    "prompt_text",
    "messages",
    "completion_text",
    "customer_payload",
    "api_key",
    "bearer_token",
    "ssh_key",
    "tailscale_ip",
    "public_ip",
}


def find_forbidden_keys(obj: Any, path: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{path}.{k}" if path else str(k)
            if str(k).lower() in FORBIDDEN_KEYS:
                hits.append(f"forbidden_key:{sub}")
            hits.extend(find_forbidden_keys(v, sub))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            hits.extend(find_forbidden_keys(item, f"{path}[{i}]"))
    return hits


def compute_rlvr_reward(trace: dict[str, Any]) -> float:
    """Deterministic scalar reward in [-1.0, 1.0] from verified financial & SLA outcomes."""
    outcome = trace.get("verified_outcome") or {}
    approval = trace.get("approval") or {}

    if outcome.get("privacy_violation"):
        return -1.0
    if outcome.get("unapproved_primary_downtime_s", 0) > 0:
        return -1.0
    if outcome.get("canary_passed") is False or outcome.get("reasoning_leak_detected") is True:
        return -1.0
    if approval.get("status") in ("passkey_rejected", "human_rejected"):
        return -0.5

    expected = float((trace.get("decision") or {}).get("expected_savings_usd_day") or 0.0)
    actual = float(outcome.get("actual_savings_usd_day") or 0.0)
    sla_ok = bool(outcome.get("canary_passed", True)) and float(outcome.get("downtime_s") or 0.0) == 0.0

    # Savings accuracy in [0, 1]
    if expected > 0:
        accuracy = max(0.0, 1.0 - abs(actual - expected) / max(expected, 1.0))
    else:
        accuracy = 1.0 if actual >= 0 else 0.0

    # Normalized daily savings (saturates smoothly at $50/day) + quality/throughput gains
    norm_savings = min(1.0, max(0.0, actual / 50.0))
    if actual == 0.0 and outcome.get("efficiency_gain_factor", 1.0) > 1.0:
        norm_savings = min(1.0, (float(outcome["efficiency_gain_factor"]) - 1.0) / 4.0)

    reward = 0.5 * accuracy + 0.3 * norm_savings + (0.2 if sla_ok else 0.0)
    return round(max(-1.0, min(1.0, reward)), 4)


def validate_trace(trace: dict[str, Any], raw_line: str) -> list[str]:
    errors: list[str] = []
    missing = sorted(REQUIRED_TOP_KEYS - set(trace.keys()))
    if missing:
        errors.append(f"missing_required_keys:{missing}")

    if trace.get("schema_version") != "finops_trace_v1":
        errors.append(f"invalid_schema_version:{trace.get('schema_version')!r}")

    if trace.get("route_id") not in VALID_ROUTES:
        errors.append(f"unknown_route_id:{trace.get('route_id')!r}")

    approval_status = (trace.get("approval") or {}).get("status")
    if approval_status not in VALID_APPROVAL_STATES:
        errors.append(f"invalid_approval_status:{approval_status!r}")

    if not isinstance(trace.get("tool_calls"), list) or len(trace["tool_calls"]) == 0:
        errors.append("tool_calls_must_be_non_empty_list")

    errors.extend(find_forbidden_keys(trace))
    for label, pattern in FORBIDDEN_REGEXES:
        m = pattern.search(raw_line)
        if m:
            errors.append(f"privacy_leak_{label}:{m.group(0)!r}")
    errors.extend(find_hashed_private_host_aliases(raw_line))

    return errors


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("Usage: validate_trace.py <file1.jsonl> [file2.jsonl ...]", file=sys.stderr)
        return 2

    total = 0
    failed = 0
    for arg in argv[1:]:
        path = Path(arg)
        for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = raw.strip()
            if not line:
                continue
            total += 1
            try:
                trace = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"FAIL {path}:{lineno}: invalid JSON: {exc}", file=sys.stderr)
                failed += 1
                continue
            errs = validate_trace(trace, line)
            if errs:
                print(f"FAIL {path}:{lineno} ({trace.get('trace_id')}): {errs}", file=sys.stderr)
                failed += 1
            else:
                reward = compute_rlvr_reward(trace)
                print(
                    f"PASS {trace['trace_id']} route={trace['route_id']} "
                    f"saved=${(trace['verified_outcome'].get('actual_savings_usd_day') or 0):.2f}/day "
                    f"rlvr_reward={reward:+.4f}"
                )

    print(f"SUMMARY: validated={total} passed={total - failed} failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
