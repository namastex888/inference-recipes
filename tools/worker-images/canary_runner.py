#!/usr/bin/env python3
"""Zero-dependency OpenAI-compatible admission & stealth health canary runner for Jerry / Arca GPU workers.

Executes the deterministic 3-prompt suite defined in canaries.json against a freshly booted
or live GPU worker (Strata, SGLang, tqLLM, llama.cpp), verifying:
  1. Exact multi-step arithmetic & non-degenerate output (catches broken quant / FP8 PLE NaNs)
  2. Coding generation coherence + steady streaming decode throughput (tok/s)
  3. 4K-token structured haystack needle retrieval + TTFT (validates KV cache & Mamba state)

Exits 0 on PASS, 1 on FAIL, 2 on usage/connection error, and prints a structured JSON receipt to stdout.

Usage:
  python3 canary_runner.py --base-url http://10.66.0.12:8000/v1 --recipe-id qwen4-35b-a3b/cmp-170hx-64gb/sglang-sm80-bf16kv
  python3 canary_runner.py --base-url http://127.0.0.1:8000/v1 --spec ../../canaries.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def load_spec(spec_ref: str) -> dict[str, Any]:
    if spec_ref.startswith(("http://", "https://")):
        with urllib.request.urlopen(spec_ref, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))
    return json.loads(Path(spec_ref).expanduser().read_text(encoding="utf-8"))


def default_spec_path() -> str:
    here = Path(__file__).resolve()
    candidates = [here.parent / "canaries.json"]
    if len(here.parents) > 2:
        candidates.append(here.parents[2] / "canaries.json")
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return "https://raw.githubusercontent.com/namastex888/inference-recipes/main/canaries.json"


def build_haystack_messages(cfg: dict[str, Any]) -> list[dict[str, str]]:
    target_tokens = int(cfg.get("target_tokens", 4000))
    needle_frac = float(cfg.get("needle_position_fraction", 0.62))
    needle_token = str(cfg["needle_token"])
    n1, n2 = int(cfg["needle_ints"][0]), int(cfg["needle_ints"][1])

    # ~52 Qwen4 tokens per deterministic telemetry log line
    total_lines = max(24, target_tokens // 52)
    needle_idx = max(1, min(total_lines - 2, int(total_lines * needle_frac)))
    lines: list[str] = []
    for i in range(total_lines):
        if i == needle_idx:
            lines.append(
                f"2026-12-05T12:{i // 60:02d}:{i % 60:02d}Z AUDIT_VERIFICATION "
                f"token={needle_token} alpha={n1} beta={n2} status=LOCKED"
            )
        else:
            node = f"worker-{(i % 12) + 1:02d}"
            temp = 44 + (i % 17)
            watts = 180 + ((i * 7) % 65)
            kv = 15 + ((i * 11) % 60)
            lines.append(
                f"2026-12-05T12:{i // 60:02d}:{i % 60:02d}Z TELEMETRY node={node} "
                f"gpu_temp_c={temp} power_w={watts} kv_pct={kv} queue=0 ok=true"
            )

    haystack = "\n".join(lines)
    return [
        {
            "role": "system",
            "content": "You are a precise log auditor. Extract exact fields without guessing.",
        },
        {
            "role": "user",
            "content": (
                "Inspect the telemetry log below. Find the single AUDIT_VERIFICATION line, "
                "output its exact `token` value and the exact sum `alpha + beta`.\n\n"
                f"{haystack}\n\n"
                "Reply concisely with the exact token and exact integer sum."
            ),
        },
    ]


def http_headers(api_key: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def discover_model(base_url: str, api_key: str | None, timeout_s: float) -> str:
    url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(url, headers=http_headers(api_key), method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    data = payload.get("data") or []
    if not data:
        raise RuntimeError(f"No models returned by {url}")
    return str(data[0]["id"])


def run_streaming_probe(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    params: dict[str, Any],
    api_key: str | None,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    timeout_s = float(params.get("timeout_s", 45))
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": float(params.get("temperature", 0.0)),
        "top_p": float(params.get("top_p", 1.0)),
        "seed": int(params.get("seed", 42)),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra_body:
        body.update(extra_body)
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=http_headers(api_key),
        method="POST",
    )

    t_start = time.perf_counter()
    t_first: float | None = None
    t_first_sentence: float | None = None
    content_chunks: list[str] = []
    reasoning_chunks: list[str] = []
    delta_chunks = 0
    usage: dict[str, Any] = {}

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if isinstance(evt.get("usage"), dict) and evt["usage"]:
                usage = evt["usage"]
            choices = evt.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            c_txt = delta.get("content") or ""
            r_txt = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if c_txt or r_txt:
                if t_first is None:
                    t_first = time.perf_counter()
                delta_chunks += 1
                if c_txt:
                    content_chunks.append(c_txt)
                    if t_first_sentence is None and len("".join(content_chunks)) >= 24:
                        joined_now = "".join(content_chunks)
                        if any(p in joined_now for p in (".", "!", "?")):
                            t_first_sentence = time.perf_counter()
                if r_txt:
                    reasoning_chunks.append(r_txt)

    t_end = time.perf_counter()
    wall_s = max(t_end - t_start, 1e-6)
    ttft_ms = round(((t_first - t_start) * 1000.0), 1) if t_first is not None else round(wall_s * 1000.0, 1)
    first_sentence_ms = (
        round(((t_first_sentence - t_start) * 1000.0), 1)
        if t_first_sentence is not None
        else round(wall_s * 1000.0, 1)
    )
    decode_s = max((t_end - t_first) if t_first is not None else wall_s, 1e-6)

    comp_tokens = int(usage.get("completion_tokens") or 0)
    if comp_tokens <= 0:
        # Fallback if a backend omits stream usage: count streamed token deltas
        comp_tokens = delta_chunks

    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    if comp_tokens > 1 and t_first is not None and decode_s > 0.01:
        decode_tps = round((comp_tokens - 1) / decode_s, 2)
    elif comp_tokens > 0:
        decode_tps = round(comp_tokens / wall_s, 2)
    else:
        decode_tps = 0.0

    content = "".join(content_chunks)
    reasoning = "".join(reasoning_chunks)
    return {
        "content": content,
        "reasoning": reasoning,
        "combined": (reasoning + "\n" + content).strip(),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "wall_s": round(wall_s, 3),
        "ttft_ms": ttft_ms,
        "first_sentence_ms": first_sentence_ms,
        "decode_tps": decode_tps,
    }


def build_voice_prefix(target_tokens: int) -> str:
    base = (
        "You are a fast, warm natural voice assistant running inside a Pipecat audio pipeline. "
        "Speak only plain conversational sentences with zero markdown, zero bullets, zero code blocks, "
        "and zero thinking tags. Delegate heavy tasks using delegate_task.\n\n"
        "Rolling Memory Block:\n"
    )
    lines = [base]
    n_lines = max(12, target_tokens // 18)
    for i in range(n_lines):
        lines.append(
            f"- Fact {i+1:02d}: service pool-{i%4+1} healthy, preferred latency under 200ms, user timezone America/Sao_Paulo."
        )
    return "\n".join(lines)


def evaluate_assertions(result: dict[str, Any], assertions: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    hay = result["combined"]
    content = result["content"]
    if assertions.get("forbid_content_reasoning_leak", True):
        for leak_tok in ("<think>", "</think>"):
            if leak_tok in content:
                failures.append(f"reasoning_leaked_into_content:{leak_tok}")
    for token in assertions.get("must_contain_all", []):
        if token not in hay:
            failures.append(f"missing_required_substring:{token}")
    for banned in assertions.get("must_not_contain_any", []):
        if banned in hay:
            failures.append(f"found_banned_substring:{banned!r}")
    min_tok = int(assertions.get("min_completion_tokens", 1))
    if result["completion_tokens"] < min_tok:
        failures.append(f"completion_tokens_below_min:{result['completion_tokens']}<{min_tok}")
    return failures


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Jerry/Arca 3-prompt canary suite against an LLM worker.")
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible base URL, e.g. http://127.0.0.1:8000/v1")
    ap.add_argument("--recipe-id", default="", help="Recipe ID in canaries.json for decode_tps/TTFT gating")
    ap.add_argument("--model", default="", help="Served model ID (auto-discovered via /v1/models if omitted)")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""), help="Optional bearer API key")
    ap.add_argument("--spec", default=default_spec_path(), help="Path or URL to canaries.json")
    ap.add_argument("--mode", choices=["auto", "standard", "voice"], default="auto", help="Canary mode (auto runs voice TTFT probe on voice recipes)")
    ap.add_argument("--timeout", type=float, default=0.0, help="Override per-probe timeout in seconds")
    args = ap.parse_args()

    try:
        spec = load_spec(args.spec)
    except Exception as exc:
        print(json.dumps({"passed": False, "error": f"spec_load_failed: {exc}"}))
        return 2

    params = dict(spec.get("default_params") or {})
    if args.timeout > 0:
        params["timeout_s"] = args.timeout

    try:
        model = args.model or discover_model(args.base_url, args.api_key or None, float(params.get("timeout_s", 45)))
    except Exception as exc:
        print(json.dumps({"passed": False, "base_url": args.base_url, "error": f"model_discovery_failed: {exc}"}))
        return 2

    thresholds = (spec.get("recipe_thresholds") or {}).get(args.recipe_id) if args.recipe_id else None
    probe_reports: list[dict[str, Any]] = []
    all_failures: list[str] = []
    measured_decode_tps: float | None = None
    measured_ttft_ms: float | None = None

    for probe in spec.get("probes", []):
        pid = probe["id"]
        if "synthetic_context" in probe:
            messages = build_haystack_messages(probe["synthetic_context"])
        else:
            messages = probe["messages"]

        try:
            res = run_streaming_probe(
                base_url=args.base_url,
                model=model,
                messages=messages,
                max_tokens=int(probe.get("max_tokens", 256)),
                params=params,
                api_key=args.api_key or None,
            )
            fails = evaluate_assertions(res, probe.get("assertions") or {})
        except Exception as exc:
            probe_reports.append({"id": pid, "passed": False, "error": str(exc)})
            all_failures.append(f"{pid}:request_error:{exc}")
            continue

        if probe.get("measure_decode_tps"):
            measured_decode_tps = res["decode_tps"]
        if probe.get("measure_ttft_ms"):
            measured_ttft_ms = res["ttft_ms"]

        probe_ok = len(fails) == 0
        if not probe_ok:
            all_failures.extend(f"{pid}:{f}" for f in fails)

        probe_reports.append(
            {
                "id": pid,
                "passed": probe_ok,
                "ttft_ms": res["ttft_ms"],
                "decode_tps": res["decode_tps"],
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "wall_s": res["wall_s"],
                "failures": fails,
            }
        )

    voice_report: dict[str, Any] | None = None
    run_voice = args.mode == "voice" or (args.mode == "auto" and "voice" in args.recipe_id.lower())
    if run_voice and isinstance(spec.get("voice_probe"), dict):
        vp = spec["voice_probe"]
        sys_prefix = build_voice_prefix(int(vp.get("warmup_prefix_target_tokens", 1200)))
        extra_body = vp.get("extra_body") or {}
        try:
            # Turn 1: Warm the VRAM Radix/Prefix cache
            run_streaming_probe(
                base_url=args.base_url,
                model=model,
                messages=[
                    {"role": "system", "content": sys_prefix},
                    {"role": "user", "content": "Say ready in two words."},
                ],
                max_tokens=16,
                params=params,
                api_key=args.api_key or None,
                extra_body=extra_body,
            )
            # Turn 2: Measure warm-prefix TTFT + Time-to-First-Spoken-Sentence
            vres = run_streaming_probe(
                base_url=args.base_url,
                model=model,
                messages=[
                    {"role": "system", "content": sys_prefix},
                    {"role": "user", "content": "Say ready in two words."},
                    {"role": "assistant", "content": "All ready."},
                    {"role": "user", "content": vp["utterance"]},
                ],
                max_tokens=int(vp.get("max_tokens", 96)),
                params=params,
                api_key=args.api_key or None,
                extra_body=extra_body,
            )
            vfails = evaluate_assertions(vres, vp.get("assertions") or {})
            if vres["reasoning"].strip():
                vfails.append("thinking_leak_in_voice_mode")
            if thresholds:
                if "max_warm_voice_ttft_ms" in thresholds and vres["ttft_ms"] > float(thresholds["max_warm_voice_ttft_ms"]):
                    vfails.append(f"voice_warm_ttft_exceeded:{vres['ttft_ms']}>{thresholds['max_warm_voice_ttft_ms']}")
                if "max_voice_first_sentence_ms" in thresholds and vres["first_sentence_ms"] > float(thresholds["max_voice_first_sentence_ms"]):
                    vfails.append(f"voice_first_sentence_exceeded:{vres['first_sentence_ms']}>{thresholds['max_voice_first_sentence_ms']}")
            all_failures.extend(f"voice:{f}" for f in vfails)
            voice_report = {
                "id": vp["id"],
                "passed": len(vfails) == 0,
                "warm_ttft_ms": vres["ttft_ms"],
                "first_sentence_ms": vres["first_sentence_ms"],
                "decode_tps": vres["decode_tps"],
                "completion_tokens": vres["completion_tokens"],
                "failures": vfails,
            }
        except Exception as exc:
            voice_report = {"id": vp["id"], "passed": False, "error": str(exc)}
            all_failures.append(f"voice:request_error:{exc}")

    if thresholds:
        min_tps = float(thresholds["min_decode_tps"])
        max_ttft = float(thresholds["max_ttft_ms"])
        if measured_decode_tps is None or measured_decode_tps < min_tps:
            all_failures.append(f"threshold_decode_tps:{measured_decode_tps}<{min_tps}")
        if measured_ttft_ms is None or measured_ttft_ms > max_ttft:
            all_failures.append(f"threshold_ttft_ms:{measured_ttft_ms}>{max_ttft}")

    passed = len(all_failures) == 0
    receipt = {
        "passed": passed,
        "base_url": args.base_url,
        "model": model,
        "recipe_id": args.recipe_id or None,
        "measured_decode_tps": measured_decode_tps,
        "measured_4k_ttft_ms": measured_ttft_ms,
        "voice_probe": voice_report,
        "thresholds": thresholds,
        "failures": all_failures,
        "probes": probe_reports,
    }
    print(json.dumps(receipt, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
