#!/usr/bin/env python3
"""
Alex 1-GPU Power-Trio OpenAI-Compatible Gateway v2.1 (:8205, 0 MiB VRAM).

Routes model="alex" across:
  - Pool A (:8000): Qwen4-35B-A3B-NVFP4 (SGLang RadixAttention + native fp4_e4m3_block16 / BF16 KV)
      -> Voice/PT-BR, natural prose, STEM/math, coding, vision, and all multi-turn sessions
  - Pool B (:8001): RecursiveSI/flint-v1.1-NVFP4 (llama-server SM120, unlimited thinking)
      -> Strict verifiable formatting / multi-constraint instruction following (IFBench/IFEval)
Decision Router (:8200): newsbang/adjudex-4b-v7 (~28 ms 5-class forward pass).

v2.1 Upgrades (Harness Serving Contract + Lab Job 38 + Lab Job 42):
  1. Emits `X-Alex-Capabilities`, `X-Alex-Replica`, `X-Alex-Lane`, `X-Alex-Pool`,
     `X-Alex-Router-Ms`, `X-Alex-Flint-Prob` headers cleanly on every response.
  2. Server-side RGB8 Image Guard: normalizes any 1-channel grayscale (L/LA/P/RGBA) data-URI
     image to 3-channel RGB8 PNG (<=1536px) before forwarding to SGLang (prevents Qwen4-VL HTTP 500!).
  3. Lab Job 38 Multimodal KV Trap Guard: strips top-level JSON body `session_id` on VLM turns
     (sticky routing stays strictly on HTTP headers `x-session-id` / `x-alex-session-id`,
     preventing SGLang req.py:977-979 from re-arming whole-set `sglang-mm-v1:` cache isolation!).
  4. Lab Job 42 Header Passthrough: forwards `x-alex-lane`, `x-alex-session-id`, `x-session-id`,
     `x-alex-turn`, `x-alex-turn-kind` straight to SGLang for 4-lane live expert telemetry.
  5. Optional lightweight JSONL routing telemetry log (`ROUTING_LOG_PATH`) for Stage-A learned router.
"""
from __future__ import annotations

import base64
import io
import json
import os
import time
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

try:
    from PIL import Image
except Exception:
    Image = None

POOL_A_URL = os.environ.get("POOL_A_URL", "http://127.0.0.1:8000")
POOL_A_MODEL = os.environ.get("POOL_A_MODEL", "Qwen/Qwen4-35B-A3B")
POOL_B_URL = os.environ.get("POOL_B_URL", "http://127.0.0.1:8001")
POOL_B_MODEL = os.environ.get("POOL_B_MODEL", "flint-v1.1")
ROUTER_URL = os.environ.get("ROUTER_URL", "http://127.0.0.1:8200/v1/systemone")
FLINT_THRESHOLD = float(os.environ.get("FLINT_THRESHOLD", "0.25"))
REPLICA_ID = os.environ.get("ALEX_REPLICA_ID", "alex-pool-a-primary")
ROUTING_LOG_PATH = os.environ.get("ROUTING_LOG_PATH", "")
MAX_IMAGE_SIDE = int(os.environ.get("ALEX_MAX_IMAGE_SIDE", "1536"))

CAPABILITIES_HEADER = (
    "contract=alex-harness-serving-v1;streaming=sse;tools=qwen4;reasoning=qwen4;"
    "vision=rgb8-guarded;read_kv_tax_hygiene=true;lane_telemetry=x-alex-lane"
)

PASSTHROUGH_HEADERS = (
    "x-alex-lane",
    "x-alex-session-id",
    "x-session-id",
    "x-alex-turn",
    "x-alex-turn-kind",
    "x-sglext-return-input-ids",
)

app = FastAPI(title="Alex Power-Trio Gateway v2.1")
_client: httpx.AsyncClient | None = None


@app.on_event("startup")
async def _startup():
    global _client
    _client = httpx.AsyncClient(
        timeout=httpx.Timeout(1200.0, connect=10.0),
        limits=httpx.Limits(max_connections=256),
    )


@app.on_event("shutdown")
async def _shutdown():
    if _client:
        await _client.aclose()


def _has_multimodal(messages: list[dict[str, Any]]) -> bool:
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and part.get("type") in (
                    "image_url",
                    "image",
                    "input_audio",
                    "video_url",
                ):
                    return True
    return False


def _normalize_data_uri_rgb8(url: str) -> tuple[str, bool]:
    """Ensure any base64 data:image/... URI is 3-channel RGB8 PNG <= MAX_IMAGE_SIDE."""
    if Image is None or not isinstance(url, str) or not url.startswith("data:image/"):
        return url, False
    comma = url.find(",")
    if comma < 0 or ";base64" not in url[:comma]:
        return url, False
    try:
        raw = base64.b64decode(url[comma + 1 :])
        with Image.open(io.BytesIO(raw)) as im:
            needs_convert = im.mode != "RGB"
            needs_resize = max(im.size) > MAX_IMAGE_SIDE
            if not needs_convert and not needs_resize:
                return url, False
            if im.mode in ("RGBA", "LA", "PA"):
                bg = Image.new("RGB", im.size, (255, 255, 255))
                alpha = im.split()[-1]
                bg.paste(im.convert("RGBA"), mask=alpha)
                rgb = bg
            else:
                rgb = im.convert("RGB")
            if needs_resize:
                rgb.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="PNG", optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/png;base64,{b64}", True
    except Exception:
        return url, False


def _guard_multimodal_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], int, bool]:
    """
    Apply two production multimodal safety invariants:
      1. Server-side RGB8 normalization for any data-URI images (prevents SGLang grayscale HTTP 500).
      2. Strip top-level JSON body `session_id` on VLM turns (Lab Job 38 req.py:977-979 trap!).
    Returns (guarded_payload, n_images_normalized, stripped_body_session_id).
    """
    msgs = payload.get("messages") or []
    has_mm = _has_multimodal(msgs)
    if not has_mm:
        return payload, 0, False

    out = dict(payload)
    stripped_sid = False
    if "session_id" in out:
        out.pop("session_id", None)
        stripped_sid = True

    n_norm = 0
    new_msgs = []
    for m in msgs:
        c = m.get("content")
        if not isinstance(c, list):
            new_msgs.append(m)
            continue
        new_parts = []
        changed = False
        for part in c:
            if isinstance(part, dict) and part.get("type") == "image_url":
                img_obj = part.get("image_url")
                if isinstance(img_obj, dict) and isinstance(img_obj.get("url"), str):
                    new_url, did = _normalize_data_uri_rgb8(img_obj["url"])
                    if did:
                        n_norm += 1
                        changed = True
                        new_img = dict(img_obj)
                        new_img["url"] = new_url
                        new_part = dict(part)
                        new_part["image_url"] = new_img
                        new_parts.append(new_part)
                        continue
            new_parts.append(part)
        if changed:
            nm = dict(m)
            nm["content"] = new_parts
            new_msgs.append(nm)
        else:
            new_msgs.append(m)
    out["messages"] = new_msgs
    return out, n_norm, stripped_sid


def _extract_last_user_text(messages: list[dict[str, Any]]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                return "\n".join(
                    p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text"
                )
    return ""


async def _pick_pool(payload: dict[str, Any]) -> tuple[str, str, str, float, float, str]:
    """Return (pool_name, upstream_url, upstream_model, router_ms, p_flint, inferred_lane)."""
    req_model = str(payload.get("model") or "alex")
    if req_model in ("qwen4-antislop", "Qwen/Qwen4-35B-A3B"):
        return "qwen4_base", POOL_A_URL, POOL_A_MODEL, 0.0, 0.0, "reasoning"
    if req_model in ("flint-v1.1", "RecursiveSI/flint-v1.1"):
        return "flint_strict_if", POOL_B_URL, POOL_B_MODEL, 0.0, 1.0, "reasoning"

    messages = payload.get("messages") or []
    non_sys = [m for m in messages if m.get("role") in ("user", "assistant")]
    if _has_multimodal(messages) or len(non_sys) > 2:
        return "qwen4_base_hysteresis", POOL_A_URL, POOL_A_MODEL, 0.0, 0.0, "coding"

    if payload.get("tools") or payload.get("response_format"):
        return "qwen4_base_tools", POOL_A_URL, POOL_A_MODEL, 0.0, 0.0, "coding"

    user_text = _extract_last_user_text(messages)
    if len(user_text) > 3000 or any(
        tag in json.dumps(messages[:1], ensure_ascii=False)
        for tag in ("⟨say:", "Unfold", "voice mode")
    ):
        lane = "voice" if any(tag in json.dumps(messages[:1], ensure_ascii=False) for tag in ("⟨say:", "Unfold", "voice mode")) else "reasoning"
        return "qwen4_base_voice_or_long", POOL_A_URL, POOL_A_MODEL, 0.0, 0.0, lane

    t0 = time.perf_counter()
    try:
        r = await _client.post(
            ROUTER_URL,
            json={
                "state": user_text[:2400],
                "questions": {
                    "intent": {
                        "type": "choice",
                        "instructions": (
                            "Classify the PRIMARY task domain of this user prompt. Choose strict_if_constraints ONLY "
                            "when the prompt imposes artificial, verifiable surface-level formatting, counting, or "
                            "linguistic rules (exact keyword/word/punctuation/consonant/syllable/sentence counts, "
                            "forbidden letters, stop-word ratios, alliteration, exact quote/sub-bullet/copying/casing "
                            "templates) as a core requirement. "
                            "Do NOT pick strict_if_constraints for multiple-choice exams (ENEM, BLUEX, OAB, GPQA, MMLU), "
                            "factual/legal/medical/history QA, NLI/entailment classification, math/STEM problems in \\boxed{}, "
                            "coding prompts returning a single code block, or ordinary prose — even when they ask you to "
                            "reply with ONLY the letter (A/B/C/D/E), a single label (SIM/NAO), 'Resposta: X', or JUST the answer."
                        ),
                        "criteria": {
                            "strict_if_constraints": (
                                "Prompt centers on obeying strict, artificial verifiable formatting/counting/linguistic "
                                "constraints (IFBench/IFEval style: forbidden letters, exact punctuation/keyword/word/sentence "
                                "counts, stop-word ratios, alliteration, exact bullet/sub-bullet/casing/copying templates)."
                            ),
                            "knowledge_exams_qa": (
                                "Multiple-choice exams (ENEM, BLUEX, OAB, GPQA, MMLU, bar/medical/university entrance exams), "
                                "factual/encyclopedic/legal/history/finance/health QA, reading comprehension, or textual "
                                "entailment/NLI classification — even if it asks to answer strictly on the last line with "
                                "'Resposta: X', ONLY one letter (A-E), one label (SIM/NAO), or JUST the answer."
                            ),
                            "math_stem": (
                                "Mathematics, combinatorics, probability, linear algebra, physics, chemistry, or CS theory "
                                "problem solving (even if it asks for the final answer inside \\boxed{} or a single number)."
                            ),
                            "coding_swe": (
                                "Software engineering, writing Python/code functions, classes, data structures, "
                                "algorithms, SQL, or debugging (even if it asks to return ONLY a single code block)."
                            ),
                            "prose_chat_voice": (
                                "Portuguese or English conversation, voice assistant replies, emails, Slack/WhatsApp "
                                "messages, essays, stories, chronicles, or natural explanations (even with casual length "
                                "guidance like 1 sentence, 2-3 paragraphs, or ~150 words)."
                            ),
                        },
                    }
                },
            },
            timeout=5.0,
        )
        r.raise_for_status()
        data = r.json()
        ans = data["answers"]["intent"]
        probs = ans["probabilities"]
        p_flint = float(probs.get("strict_if_constraints", 0.0))
        router_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        cls = ans.get("answer", "general")
        lane_map = {
            "coding_swe": "coding",
            "prose_chat_voice": "voice",
            "math_stem": "reasoning",
            "knowledge_exams_qa": "reasoning",
            "strict_if_constraints": "reasoning",
        }
        inferred_lane = lane_map.get(cls, "reasoning")
        if cls == "strict_if_constraints" or p_flint >= FLINT_THRESHOLD:
            return "flint_strict_if", POOL_B_URL, POOL_B_MODEL, router_ms, p_flint, inferred_lane
        return f"qwen4_base_{cls}", POOL_A_URL, POOL_A_MODEL, router_ms, p_flint, inferred_lane
    except Exception:
        router_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return "qwen4_base_fallback", POOL_A_URL, POOL_A_MODEL, router_ms, 0.0, "reasoning"


def _log_decision(record: dict[str, Any]) -> None:
    if not ROUTING_LOG_PATH:
        return
    try:
        with open(ROUTING_LOG_PATH, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


@app.get("/health")
async def health():
    checks = {}
    for name, url in [
        ("pool_a_qwen4", f"{POOL_A_URL}/health"),
        ("pool_b_flint", f"{POOL_B_URL}/health"),
        ("router_adjudex", ROUTER_URL.replace("/v1/systemone", "/health")),
    ]:
        try:
            r = await _client.get(url, timeout=3.0)
            checks[name] = r.status_code == 200
        except Exception:
            checks[name] = False
    ok = all(checks.values())
    return JSONResponse(
        {"status": "ok" if ok else "degraded", "version": "2.1", "components": checks},
        status_code=200 if ok else 503,
        headers={"X-Alex-Capabilities": CAPABILITIES_HEADER, "X-Alex-Replica": REPLICA_ID},
    )


@app.get("/v1/models")
async def list_models():
    return JSONResponse(
        {
            "object": "list",
            "data": [
                {"id": "alex", "object": "model", "owned_by": "namastex-power-trio"},
                {"id": "qwen4-antislop", "object": "model", "owned_by": "namastex-pool-a"},
                {"id": "flint-v1.1", "object": "model", "owned_by": "namastex-pool-b"},
            ],
        },
        headers={"X-Alex-Capabilities": CAPABILITIES_HEADER, "X-Alex-Replica": REPLICA_ID},
    )


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    raw_payload = await request.json()
    payload, n_rgb8_norm, stripped_sid = _guard_multimodal_payload(raw_payload)
    pool_name, upstream_url, upstream_model, router_ms, p_flint, inferred_lane = await _pick_pool(payload)

    fwd_payload = dict(payload)
    fwd_payload["model"] = upstream_model

    # Forward client telemetry / sticky-session headers cleanly (never body session_id on VLM!)
    fwd_headers: dict[str, str] = {}
    for h in PASSTHROUGH_HEADERS:
        val = request.headers.get(h)
        if val:
            fwd_headers[h] = val
    effective_lane = fwd_headers.setdefault("x-alex-lane", inferred_lane)

    extra_headers = {
        "X-Alex-Pool": pool_name,
        "X-Alex-Router-Ms": str(router_ms),
        "X-Alex-Flint-Prob": f"{p_flint:.4f}",
        "X-Alex-Lane": effective_lane,
        "X-Alex-Replica": REPLICA_ID,
        "X-Alex-Capabilities": CAPABILITIES_HEADER,
    }
    if n_rgb8_norm > 0:
        extra_headers["X-Alex-Image-Rgb8-Normalized"] = str(n_rgb8_norm)
    if stripped_sid:
        extra_headers["X-Alex-Vlm-Body-Session-Stripped"] = "1"

    _log_decision({
        "ts": round(time.time(), 3),
        "pool": pool_name,
        "lane": effective_lane,
        "router_ms": router_ms,
        "p_flint": round(p_flint, 4),
        "rgb8_norm": n_rgb8_norm,
        "stripped_sid": stripped_sid,
        "turn_kind": fwd_headers.get("x-alex-turn-kind", ""),
        "stream": bool(fwd_payload.get("stream")),
    })

    if fwd_payload.get("stream"):
        req = _client.build_request(
            "POST", f"{upstream_url}/v1/chat/completions", json=fwd_payload, headers=fwd_headers
        )
        upstream_resp = await _client.send(req, stream=True)

        async def _stream():
            try:
                async for chunk in upstream_resp.aiter_bytes():
                    yield chunk
            finally:
                await upstream_resp.aclose()

        return StreamingResponse(
            _stream(),
            status_code=upstream_resp.status_code,
            media_type="text/event-stream",
            headers=extra_headers,
        )

    r = await _client.post(f"{upstream_url}/v1/chat/completions", json=fwd_payload, headers=fwd_headers)
    body = r.json()
    if isinstance(body, dict):
        body["alex_routing"] = {
            "pool": pool_name,
            "upstream_model": upstream_model,
            "router_ms": router_ms,
            "p_flint": round(p_flint, 4),
            "lane": effective_lane,
            "rgb8_normalized": n_rgb8_norm,
        }
    return JSONResponse(body, status_code=r.status_code, headers=extra_headers)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8205")), log_level="warning")
