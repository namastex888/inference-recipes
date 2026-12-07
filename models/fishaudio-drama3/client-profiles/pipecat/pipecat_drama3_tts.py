"""Drop-in streaming TTS client for Fish Audio Drama 3 (`sglang-omni`) in voice pipelines.

Designed to pair with `models/qwen4/client-profiles/pipecat/pipecat_qwen4_voice.py`:
  - Streams raw 16-bit mono PCM (`44,100 Hz` native Drama 3 output) over persistent HTTP keep-alive
  - Supports fixed assistant voice identity via `references` (audio_path + transcript; Radix-cached
    at ~52 ms TTFA on 1x RTX 5090 32GB!)
  - Optional linear PCM16 downsampling to 24,000 Hz or 16,000 Hz for WebRTC/telephony pipelines
  - Strictly intended for first-party assistant spoken replies under Fish Audio Community License
    v1.0 Section III(c)(1) (NOT third-party standalone TTS-as-a-Service).
"""
from __future__ import annotations

import array
import os
from dataclasses import dataclass
from typing import AsyncIterator

import httpx


@dataclass(frozen=True)
class Drama3VoiceProfile:
    """Consented reference voice clip for consistent assistant identity."""

    name: str
    audio_path: str  # Server-local path (under --allowed-local-media-path) or allowed URL
    transcript: str


class Drama3StreamingTTSClient:
    """Async streaming PCM client for SGLang-Omni Fish Audio Drama 3."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        voice_profile: Drama3VoiceProfile | None = None,
        target_sample_rate: int | None = None,
        temperature: float = 1.0,
        top_p: float = 0.9,
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = (base_url or os.environ.get("ALEX_VOICE_TTS_BASE_URL", "http://127.0.0.1:8102")).rstrip("/")
        self.api_key = api_key or os.environ.get("ALEX_VOICE_TTS_API_KEY", "")
        self.voice_profile = voice_profile
        self.target_sample_rate = target_sample_rate
        self.temperature = temperature
        self.top_p = top_p

        headers = {
            "X-Alex-License-Scope": "product-assistant-voice",
            "Connection": "keep-alive",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=3.0, read=timeout_s, write=5.0, pool=3.0),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16, keepalive_expiry=120.0),
            headers=headers,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def stream_pcm(
        self,
        text: str,
        voice_profile: Drama3VoiceProfile | None = None,
    ) -> AsyncIterator[tuple[bytes, int]]:
        """Yield `(pcm16_mono_bytes, sample_rate_hz)` chunks as soon as audio frames arrive."""
        profile = voice_profile or self.voice_profile
        payload: dict[str, object] = {
            "input": text,
            "stream": True,
            "response_format": "pcm",
            "temperature": self.temperature,
            "top_p": self.top_p,
        }
        if profile is not None:
            payload["references"] = [
                {"audio_path": profile.audio_path, "text": profile.transcript}
            ]

        remainder = b""
        async with self._client.stream("POST", f"{self.base_url}/v1/audio/speech", json=payload) as resp:
            resp.raise_for_status()
            src_sr = int(resp.headers.get("x-sample-rate", "44100"))
            dst_sr = self.target_sample_rate or src_sr

            async for raw in resp.aiter_bytes():
                if not raw:
                    continue
                data = remainder + raw
                even_len = len(data) - (len(data) % 2)
                remainder = data[even_len:]
                pcm = data[:even_len]
                if not pcm:
                    continue
                if dst_sr != src_sr:
                    pcm = resample_pcm16_mono(pcm, src_sr, dst_sr)
                yield pcm, dst_sr


def resample_pcm16_mono(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Zero-dependency linear resampler for 16-bit signed little-endian mono PCM chunks."""
    if src_rate == dst_rate or len(pcm) < 4:
        return pcm
    src = array.array("h")
    src.frombytes(pcm)
    n_src = len(src)
    n_dst = max(1, int(round(n_src * dst_rate / src_rate)))
    ratio = (n_src - 1) / max(1, n_dst - 1) if n_dst > 1 else 0.0
    dst = array.array("h", [0]) * n_dst
    for i in range(n_dst):
        pos = i * ratio
        idx = int(pos)
        frac = pos - idx
        s0 = src[idx]
        s1 = src[idx + 1] if idx + 1 < n_src else s0
        dst[i] = int(round(s0 + (s1 - s0) * frac))
    return dst.tobytes()
