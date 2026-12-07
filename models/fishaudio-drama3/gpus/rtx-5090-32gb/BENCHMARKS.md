# Fish Audio Drama 3 (`fishaudio/drama-3-int4`) — 1× RTX 5090 32GB (`sm_120`)

> **First verified single-32GB CUDA serving recipe for Fish Audio Drama 3.**
> Upstream documentation marks 32 GB serving as unverified due to the default `6 GiB` preprocessing reserve and `max_new_tokens=2048` vocoder frame cap. By calibrating the three stage budgets to exact empirical footprints (`preprocessing=2GiB`, `tts_engine=0.75`, `vocoder=0.15`, `max_new_tokens=1024`), the complete 35B MoE (3B active) + Codebook-MTP + 44.1 kHz streaming vocoder pipeline runs comfortably in **`29.2 / 31.8 GiB` VRAM (`2.69 GiB` free)** with **all CUDA graphs enabled** and **`40.7–52.1 ms` TTFA** at `c=1`.

---

## 1. License & Compliance Boundary (Read Before Deploying)

`fishaudio/drama-3` and `fishaudio/drama-3-int4` are governed by the **Fish Audio Community License Agreement v1.0** (`2026-10-13`):

- **Explicitly Permitted (Section III(c)(1) Carve-Out — NOT a Hosted Service):**
  Generating spoken audio for your own product or first-party AI assistants (*"generating speech for content that You create, select, or control, or that Your own product generates (for example, narration, dubbing, game or app characters, or an assistant's spoken replies), and delivering that speech in or with Your products or services"*). Free for commercial use while aggregate annual gross revenue is **under USD 500,000** (30-day written notice + 90-day transition period upon crossing the threshold).
- **Mandatory Attribution & Restrictions (Section IV):**
  Display `"Built with Fish Audio"` prominently in product docs/UI/about page; do not clone voices without prior consent; do not strip provenance watermarks; do not use outputs to train or distill competing TTS/audio models.
- **Strictly Prohibited Without Separate Commercial License (Section III(c)):**
  Exposing `/v1/audio/speech` as a public standalone TTS-as-a-Service or voice-cloning API for third parties sending arbitrary text/audio. Always isolate this endpoint behind private internal assistant service credentials.

---

## 2. Verified Environment & Launch Command

- **GPU:** `1× NVIDIA GeForce RTX 5090 32GB` (`32,607 MiB`, Blackwell `sm_120`, driver `610.57.04`)
- **Docker Image:** `hongccc/sglang-omni:dev` (`torch 2.14.1+cu130`, CUDA `13.0`, `sglang-omni==0.2.0` + `.[fishaudio]`)
- **Weights:** `fishaudio/drama-3-int4` (`24.0 GB` disk, `19.98 GB` engine weights in VRAM; hybrid W4A16 GPTQ-Marlin routed experts/attention + BF16 shared expert & audio decoder) + codec `fishaudio/s2-pro` (`1.52 GiB`)
- **Startup Time:** `~5.5 min` on first cold boot (one-time `nvcc/ptxas -arch sm_120f` JIT compilation — persist `/root/.triton` and `/root/.cache` across restarts!), **`44 s`** on warm boot.

```bash
sgl-omni serve \
  --model-path fishaudio/drama-3-int4 \
  --host 127.0.0.1 \
  --port 8000 \
  --preprocessing.total_reserve_bytes 2GiB \
  --preprocessing.factory.reference_encode_graph_max_seconds 0 \
  --tts_engine.gpu_memory_fraction 0.75 \
  --tts_engine.factory.max_running_requests 16 \
  --tts_engine.factory.max_new_tokens 1024 \
  --vocoder.gpu_memory_fraction 0.15 \
  --vocoder.factory.stream_slot_count 32 \
  --vocoder.factory.non_streaming_cuda_graph_max_frames 0
```

### Why Every Flag Matters on 32 GB

| Flag | Default | 32 GB Verified | Empirical Reason |
|---|---:|---:|---|
| `--preprocessing.total_reserve_bytes` | `6GiB` | **`2GiB`** | Codec weights use exactly `1.52 GiB` (`1536MiB` OOMs by `12 MiB`); `2GiB` leaves `~490 MiB` working headroom and frees `4 GiB` vs default. |
| `--preprocessing.factory.reference_encode_graph_max_seconds` | `20.0` | **`0`** | Skips 20 reference-audio CUDA graphs; eager encoding keeps cloning at `52.1 ms` TTFA (Radix-cached fixed voice) within `2GiB`. |
| `--tts_engine.gpu_memory_fraction` | `0.65` | **`0.75`** | Allocates `19.98 GB` weights + `1.02 GB` Mamba (`16` slots) + `2.22 GB` Pure BF16 KV (**`50,606` KV tokens**) + Unified Radix Cache (`RustUnifiedTreeCore`). |
| `--tts_engine.factory.max_new_tokens` | `2048` | **`1024`** | `1024` frames ≈ `47.6 s` continuous speech per chunk (long text auto-chunks); fits safely inside the `1,445`-frame vocoder share (`28.26 GiB` share, `25.59 GiB` held). |
| `--vocoder.gpu_memory_fraction` | `0.15` | **`0.15`** | Enables batched streaming window CUDA graphs (`4x4=0.41x` GPU time) in `float16` overlap decode on `sm_120`. |
| `--vocoder.factory.stream_slot_count` | `256` | **`32`** | Right-sized for `max_running_requests=16` on a single 32 GB GPU. |
| `--vocoder.factory.non_streaming_cuda_graph_max_frames` | `512` | **`0`** | Voice assistants stream PCM (`"stream": true`); saves CUDA graph capture VRAM for streaming headroom. |

> **SM120 runtime notes (from startup logs):** `Drama 3 codebook sampling: PyTorch, untested GPU sm_120`, `Drama 3 tower fused layers: off, untested GPU sm_120`, `Drama 3 vocoder: falling back to overlap decoding` (FA3 incremental decode targets SM8x/9x). Even with these conservative fallbacks, Blackwell's memory bandwidth delivers **`40.7 ms` TTFA** and **`50.37×` real-time throughput**.

---

## 3. Measured Streaming Benchmarks (`44.1 kHz` PCM, PT-BR + EN)

Workload: 8 realistic conversational assistant turns (5 Brazilian Portuguese including currency `R$ 1.249,90`, `PIX`, `CPF`, `LGPD`, and `[laughs]` tags + 3 English including `[sighs]`/`[laughs]` tags), streamed as raw 16-bit mono PCM (`"stream": true, "response_format": "pcm", "temperature": 1.0, "top_p": 0.9`).

### A. Plain Streaming TTS (`c=1` through `c=16`)

| Concurrency | OK / Err | TTFA p50 | TTFA p95 | RTF Mean | RTF p95 | Aggregate Real-Time | Peak VRAM | Avg / Peak Watts | Wh / 1,000 audio-s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **c=1** | 8 / 0 | **`40.7 ms`** | **`41.6 ms`** | **`0.119`** (`8.4×`) | `0.120` | **`8.29×`** | `29,907 MiB` | `293 / 295 W` | `9.82 Wh` |
| **c=2** | 8 / 0 | **`48.2 ms`** | `256.0 ms` | **`0.164`** (`6.1×`) | `0.182` | **`11.72×`** | `29,907 MiB` | `267 / 294 W` | `6.32 Wh` |
| **c=4** | 8 / 0 | **`54.5 ms`** | `736.2 ms`¹ | **`0.215`** (`4.7×`) | `0.266` | **`16.66×`** | `29,907 MiB` | `251 / 302 W` | `4.19 Wh` |
| **c=8** | 16 / 0 | **`71.0 ms`** | **`150.0 ms`** | **`0.214`** (`4.7×`) | `0.229` | **`30.77×`** | `29,909 MiB` | `315 / 331 W` | `2.84 Wh` |
| **c=16** | 16 / 0 | **`228.8 ms`** | **`250.8 ms`** | **`0.267`** (`3.7×`) | `0.278` | **`50.37×`** | **`29,913 MiB`** | `336 / 368 W` | **`1.855 Wh`** |

¹ One-off cold shape spike on `c=4`; subsequent warm cloned `c=4` measured **`139.5 ms` p95**.

- **Barge-in cancel latency (5 runs, immediate stream abort + `/health` check):** **`0.13 ms` p50 / `0.19 ms` p95**.
- **Peak VRAM across entire sweep:** **`29,913 / 32,607 MiB` (`2.69 GiB` free)** — flat to within `6 MiB` from `c=1` to `c=16`.

### B. Fixed Assistant Voice Cloning (`references` w/ PT-BR `.wav` + transcript, Radix-cached)

Locking a consistent assistant persona via `references` keeps volume (`min_rms >= 0.072`) and voice timbre rock-solid across both PT-BR and EN turns while keeping TTFA sub-65ms up to `c=4`:

| Concurrency | OK / Err | TTFA p50 | TTFA p95 | RTF Mean | Aggregate Real-Time | Min Audio RMS |
|---:|---:|---:|---:|---:|---:|---:|
| **c=1 (cloned)** | 8 / 0 | **`52.1 ms`** | **`52.8 ms`** | **`0.121`** (`8.3×`) | **`8.14×`** | `0.0748` |
| **c=4 (cloned)** | 8 / 0 | **`64.5 ms`** | **`139.5 ms`** | **`0.177`** (`5.6×`) | **`20.56×`** | `0.0745` |
| **c=8 (cloned)** | 16 / 0 | **`125.4 ms`** | **`209.8 ms`** | **`0.219`** (`4.6×`) | **`30.42×`** | `0.0723` |

---

## 4. Voice Economics & Mouth-to-Ear Latency Budget

- **Throughput capacity per `1× RTX 5090`:** `50.37×` real-time = **`181,332` audio-seconds / GPU-hour** (`50.4` hours of `44.1 kHz` speech per GPU-hour).
- **Cost per hour of generated speech:**
  - At `$0.7611/h` (Brazil 1× RTX 5090 share): **`$0.0151 / hour of speech`** (`$0.00025 / minute`).
  - At `$0.59/h` (US 1× RTX 5090): **`$0.0117 / hour of speech`**.
  - Energy efficiency at `c=16`: **`1.855 Wh / 1,000 audio-s`** (`6.68 Wh / hour of speech`).
- **Combined Brazil Voice Assistant Box (`2× RTX 5090`: GPU 0 `Strata Voice Qwen4` + GPU 1 `Drama 3 INT4`):**
  - LLM TTFT (GPU 0, `Qwen4-35B-A3B` Pure FP16 KV, `enable_thinking=false`): **`~94 ms`**
  - TTS TTFA (GPU 1, `Drama 3 INT4` cloned voice, `0 ms` intra-box hop): **`~52 ms`**
  - Regional RTT (`g10` ↔ Brazil node): **`~13 ms`**
  - **Total LLM + TTS budget: `~160 ms`** (leaving `>300 ms` margin for STT + network under a `<480 ms` mouth-to-ear target!).
