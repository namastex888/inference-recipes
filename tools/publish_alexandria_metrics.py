#!/usr/bin/env python3
"""
Automated fail-closed publisher from benchmark runners / CI -> Alexandria Public Metrics DB (Cloudflare D1).

Usage:
  python3 tools/publish_alexandria_metrics.py --all --dry-run
  ALEXANDRIA_METRICS_PUBLISH_TOKEN=... python3 tools/publish_alexandria_metrics.py --all
  ALEXANDRIA_METRICS_PUBLISH_TOKEN=... python3 tools/publish_alexandria_metrics.py --feed power-trio-bench

Can also be imported directly by benchmark harnesses:
  from tools.publish_alexandria_metrics import publish_feed_dict
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENDPOINT = "https://automagik.si/api/alexandria/metrics/publish"
SOURCE_REPO = "namastex888/inference-recipes"

# Direct feeds owned by inference-recipes matching the locked /api/alexandria/metrics/publish allowlist.
# (open, alex-bench, model-cards, engine-quality-ranking, pricing are published by automagik-si/alexandria.)
FEED_FILES: dict[str, Path] = {
    "recipes": REPO_ROOT / "recipes.json",
    "gpu-economics": REPO_ROOT / "gpu-economics.json",
    "decision-routers": REPO_ROOT / "decision-routers.json",
    "power-trio-bench": REPO_ROOT / "power-trio-bench.json",
}

MAX_BODY_BYTES = 512 * 1024

# Fail-closed privacy & hygiene patterns (must NEVER enter public metrics DB)
PRIVATE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("tailscale_cgnat_ip", re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")),
    ("rfc1918_10_ip", re.compile(r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")),
    ("rfc1918_192_ip", re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b")),
    ("internal_host_alias", re.compile(r"\b(?:arca-pool-[a-z0-9-]+|pro6000-br\d+|5090-br\d+)\b", re.I)),
    ("secret_token_pattern", re.compile(r"\b(?:sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,})\b")),
]


def git_head_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(REPO_ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def compact_json_and_sha256(payload: Any) -> tuple[str, str]:
    # Matches CF Pages Worker JSON.stringify(payload) contract: compact UTF-8 JSON without key re-sorting.
    compact = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(compact.encode("utf-8")).hexdigest()
    return compact, digest


def default_published_by() -> str:
    override = (os.environ.get("ALEXANDRIA_PUBLISHED_BY") or "").strip()
    if override:
        return override
    if os.environ.get("GITHUB_ACTIONS", "").lower() == "true":
        return "github-actions"
    return "recipes-cli"


def check_public_hygiene(feed_name: str, compact_text: str) -> list[str]:
    violations: list[str] = []
    for label, pattern in PRIVATE_PATTERNS:
        m = pattern.search(compact_text)
        if m:
            violations.append(f"{feed_name}: matched {label} ({m.group(0)!r})")
    return violations


def build_envelope(
    feed_name: str,
    payload: dict[str, Any],
    source_commit: str | None = None,
    published_by: str | None = None,
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError(f"Feed {feed_name!r} payload must be a JSON object")
    compact, digest = compact_json_and_sha256(payload)
    violations = check_public_hygiene(feed_name, compact)
    if violations:
        raise ValueError("Public hygiene gate FAILED (refusing to publish):\n  " + "\n  ".join(violations))
    now_utc = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    return {
        "feed_name": feed_name,
        "updated_at_utc": now_utc,
        "sha256": digest,
        "source_repo": SOURCE_REPO,
        "source_commit": source_commit or git_head_sha(),
        "published_by": published_by or default_published_by(),
        "payload": payload,
    }


def publish_feed_dict(
    feed_name: str,
    payload: dict[str, Any],
    *,
    endpoint: str = DEFAULT_ENDPOINT,
    token: str | None = None,
    dry_run: bool = False,
    source_commit: str | None = None,
    published_by: str | None = None,
) -> dict[str, Any]:
    env = build_envelope(feed_name, payload, source_commit=source_commit, published_by=published_by)
    body = json.dumps(env, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(body) > MAX_BODY_BYTES:
        raise ValueError(f"Feed {feed_name!r} body {len(body)} bytes exceeds {MAX_BODY_BYTES}-byte edge cap")
    if dry_run:
        return {
            "status": "dry_run_ok",
            "feed_name": feed_name,
            "bytes": len(body),
            "sha256": env["sha256"][:16],
            "updated_at_utc": env["updated_at_utc"],
            "source_commit": env["source_commit"],
            "published_by": env["published_by"],
        }

    tok = (token or os.environ.get("ALEXANDRIA_METRICS_PUBLISH_TOKEN") or "").strip()
    if not tok:
        raise RuntimeError("Missing ALEXANDRIA_METRICS_PUBLISH_TOKEN (use --dry-run to validate offline)")

    req = urllib.request.Request(
        endpoint,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {tok}",
            "User-Agent": "inference-recipes-metrics-publisher/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
            except Exception:
                parsed = {"raw": raw[:300]}
            return {"status": resp.status, "feed_name": feed_name, "sha256": env["sha256"][:16], "response": parsed}
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"Publish failed for {feed_name}: HTTP {e.code} -> {err_body}") from e


def main() -> int:
    ap = argparse.ArgumentParser(description="Publish sanitized benchmark/cost feeds to Alexandria Public Metrics DB.")
    ap.add_argument("--feed", action="append", choices=sorted(FEED_FILES.keys()), help="Specific feed(s) to publish.")
    ap.add_argument("--all", action="store_true", help="Publish all canonical feeds in inference-recipes.")
    ap.add_argument("--endpoint", default=os.environ.get("ALEXANDRIA_METRICS_PUBLISH_URL", DEFAULT_ENDPOINT))
    ap.add_argument("--dry-run", action="store_true", help="Validate schema, SHA-256, and privacy hygiene without POSTing.")
    args = ap.parse_args()

    selected = list(FEED_FILES.keys()) if args.all else (args.feed or [])
    if not selected:
        ap.error("Specify --all or at least one --feed")

    results = []
    for fname in selected:
        path = FEED_FILES[fname]
        payload = json.loads(path.read_text(encoding="utf-8"))
        res = publish_feed_dict(fname, payload, endpoint=args.endpoint, dry_run=args.dry_run)
        results.append(res)
        print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
