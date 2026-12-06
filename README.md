# Inference Recipes

**One-command, community-tested LLM inference recipes for consumer GPUs.**

Squeeze every last `tok/s`, megabyte of VRAM, and watt out of consumer RTX 30/40/50-series rigs — **zero KV quantization (pure BF16 KV)** for primary profiles, real coding benchmarks, and reproducible receipts.

## Quick Start (1 command)

```bash
git clone https://github.com/namastex888/inference-recipes.git && cd inference-recipes
./deploy.sh --model inkling2-mini --model-dir /path/to/Inkling-2-Mini-NVFP4 --venv /path/to/vllm/.venv
```

Preview the exact command without launching:
```bash
./deploy.sh --model inkling2-mini --model-dir /path/to/Inkling-2-Mini-NVFP4 --venv /path/to/vllm/.venv --dry-run
```

---

## Model Families

| Model Family | Status | Verified Consumer GPU Rigs | Best Verified Throughput | Folder |
|---|---|---|---|---|
| **Inkling-2-Mini** *(26.4B MoE, NVFP4, DSpark + [HF Variants](models/inkling2-mini/VARIANTS.md))* | **Live & Verified** | 2× RTX 4060 Ti 16GB (SM89, no P2P) | **350.77 tok/s** steady (`Prime`, 16s @ 200k) · **334.05 tok/s** (`Base`) · **315.0 tok/s** (`Prime`, 8s @ 262k) | [models/inkling2-mini](models/inkling2-mini/README.md) |
| **Qwen4-35B-A3B** *(35B MoE, 3.8B active, GDN/QSA + 20B PLE, Native Vision, **7-GPU Multi-Engine Ranking**)* | **Live & Verified** | **7 GPU Configs:** RTX PRO 6000 Max-Q 96GB · RTX PRO 5000 48GB · RTX 5090 32GB · 2× RTX 5070 Ti 16GB · RTX 4090 48GB · 2× RTX 4060 Ti 16GB · CMP 170HX 64GB | **`5,306.7 tok/s`** (`PRO 6000 96GB` `c=128`, `14.5 Wh/1M`) · **`2,669.1 tok/s`** (`CMP 170HX 64GB` SM80 patch, **Pure BF16 KV**, **`$0.045/1M`** / `$0.039` floor!) · **`567.5 / 391.3 tok/s`** (`RTX 5090` `c=1`) | [models/qwen4](models/qwen4/README.md) · [7-GPU Ranking](models/qwen4/MULTI-GPU-RANKING.md) |

---

## Featured Leaderboard — Qwen4-35B-A3B (2× RTX 4060 Ti 16GB, Ada SM89, No P2P)

Benchmarked across **4 engines** (`SGLang NVFP4`, `Strata qwen4-opt`, `tqLLM 2.0.0`, `llama.cpp`) with Q4+ weights only, `reasoning_effort=high`, `<= 200 ms` `nvidia-smi` telemetry, full-context admission proofs, and multi-agent Realism-Bench v2.0 swarm runs.

| Profile & Engine | KV Cache | Context × Slots | Spec / Architecture | 1-Stream | Peak Aggregate | Highlights | Recipe |
|---|---|---|---:|---:|---:|---|---|
| **`sglang-maxtps-s64`** (SGLang NVFP4) | FP8 KV (`164K`) | `131K` (`64` seqs) | TP2 NVFP4 + BF16 Mamba | 63.3 tok/s | **`924.59 tok/s` pk** (`837.9` E2E @ `c=64`) | All-time consumer record (`64/64` OK, `0` OOM) | [rtx-4060-ti-16gb-x2](models/qwen4/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **`sglang-131k-nvfp4-s32`** (SGLang NVFP4) | **Pure BF16 KV** | `131K` (`32` seqs) | TP2 NVFP4 + BF16 Mamba | 63.3 / 61.0 | **`588.63 tok/s`** (`588.8` pk @ `c=32`) | Zero KV quant record (`+67.8%` vs Inkling-2-Mini-Prime) | [rtx-4060-ti-16gb-x2](models/qwen4/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **`strata-w24-batch48`** *(27-line patch)* | `Q4_0` KV (`393K`) | `8K × 48` | `WINDOW_MAX_T=24` + `NTILES=3` | 144.4 tok/s | **`585.56 tok/s` pk** (`407.5` E2E @ `c=48`) | `+63.1%` over vanilla `w8`, `100%` experts in VRAM | [rtx-4060-ti-16gb-x2](models/qwen4/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **`strata-w16-batch32`** (Strata stock flag) | `Q4_0` KV (`524K`) | `16K × 32` | `WINDOW_MAX_T=16` adaptive | **144.4 tok/s** | **`560.1 tok/s` pk** (`419.1` E2E @ `c=32`) | Adaptive `c=1` MTP ↔ `c=32` (`+56%` vs `w8`) | [rtx-4060-ti-16gb-x2](models/qwen4/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **`strata-swarm-6x131k-pipedmtp`** (Strata `v0.2.28`) | `Q4_0` KV (`786K` + `12G` RAM) | **`131K × 6`** | `PIPED_MTP=1` Zero-Compaction | **124.4 tok/s** | **`300.41 tok/s`** (`292.9` live 5-slot, `328K` KV!) | **41.6m** Realism-Bench v2.0 PASS (`207.7 FPS`, `$0.020`) | [Recipe Card](models/qwen4/gpus/rtx-4060-ti-16gb-x2/RECIPE-CARD.md) |
| **`sglang-swarm-vision-hicache-s16`** (SGLang) | FP8 (`87K`+`354K` RAM) | **`80K` (`16` seqs)** | **Native Vision** + Host-Only Mamba + `LPM` | 62.0 tok/s | **`255.5 tok/s`** live swarm | **5× 720p PNGs in `13.10 s`** (`1,033 MiB` free), `89.1%` cache | [rtx-4060-ti-16gb-x2](models/qwen4/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **`strata-262k-mtp-pipe2`** *(default)* | **Pure FP16 KV** | **`262K` × 1** | Native `Q4_0` MTP + 2-stage pipe | **127.2 / 108.2** *(145.4 pk)* | **127.24 tok/s** (`205.4` code edit) | `262K` admission PASS (`2,500 / 1,532 MiB` free) | [rtx-4060-ti-16gb-x2](models/qwen4/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| `tqLLM 2.0.0` (`--split layer --split-at 20`) | FP16 / GGUF | `262K` (`16×16K`) | Flash-Next greedy MTP + `40.5K` vocab | **149.28** *(JSON `temp=0`)* | `211.41 tok/s` (`c=16`) | `0.35 s` 48K cache reuse; `40.8 tok/s` @ `temp=1.0` | [rtx-4060-ti-16gb-x2](models/qwen4/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| `llama-262k-tensor-mtp` (`llama.cpp`) | **Pure F16 KV** | **`262K` × 1** | Tensor-split + native MTP3 | 83.5 / 70.4 | 83.52 tok/s (`c=1`) | Cross-engine reference | [rtx-4060-ti-16gb-x2](models/qwen4/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |

---

## Featured Leaderboard — Inkling-2-Mini (BF16 KV only)

All rows measured on realistic 4k coding prompts (`1,024` output tokens, `temperature=1.0`, `reasoning_effort=high`, full-context admission proofs `PASS` at `>= 150 MiB` headroom) and 95k long-context coding prompts, with `<= 200 ms` `nvidia-smi` telemetry.

| GPU Rig | Profile | Context | Max Seqs | Spec Decode | 1-stream (4k / 95k) | Peak Steady (Streams) | Peak Batch | Card Power (steady / peak) | Recipe |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | `200k-dspark-s16-dynspec` | 200,000 | 16 | Dyn DSpark `7/5/3` + CG trim + Ada 2-stage | **86.4 / 85.5 tok/s** | **334.05 tok/s** (16) | **201.68 tok/s** | 83–86 W / 103 W (of 165 W) | [rtx-4060-ti-16gb-x2](models/inkling2-mini/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | `262k-dspark-s8-dynspec` *(default)* | **262,144** | **8** | Dyn DSpark `7/5` + CG trim + Ada 2-stage | **85.4 / 74.6 tok/s** *(83.6 peak)* | **263.48 tok/s** (8) | **171.81 tok/s** | 86–88 W / 103 W (of 165 W) | [rtx-4060-ti-16gb-x2](models/inkling2-mini/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | `200k-dspark-s16-b2048` | 200,000 | 16 | DSpark (7) + TMA guard | **86.7 / 89.3 tok/s** | **298.5 tok/s** *(peak 310.6)* (16) | **185.2 tok/s** | 82–92 W / 103 W (of 165 W) | [rtx-4060-ti-16gb-x2](models/inkling2-mini/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | `262k-dspark-s4` | 262,144 | 4 | DSpark (7) | 85.8 / 73.1 tok/s | 175.0 tok/s (4) | 128.4 tok/s | 84–94 W / 104 W (of 165 W) | [rtx-4060-ti-16gb-x2](models/inkling2-mini/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |
| **2× RTX 4060 Ti 16GB (SM89, no P2P)** | `262k-nospec-s16` | 262,144 | 16 | None | 56.9 / 41.3 tok/s | 256.8 tok/s (16) | 173.5 tok/s | 81–91 W / 104 W (of 165 W) | [rtx-4060-ti-16gb-x2](models/inkling2-mini/gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) |

> **Have a different GPU rig** (2× RTX 3090, 1× RTX 4090, 2× RTX 4070 Ti Super, 2× RTX 5060 Ti, 1× RTX 5090, 2× RTX 5070 Ti) or a **Qwen4** recipe? Copy `models/<model>/gpus/_template/`, run the benchmark, and open a PR — see [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Public Inference Library (`recipes.json`), GPU Economics (`gpu-economics.json`), Dynamic Pools (`jerry-pools.json`), & Canaries (`canaries.json`)

Every verified profile is published as a structured, 3DMark-style recipe entry in **[`recipes.json`](recipes.json)** alongside our multi-GPU economics & power telemetry feed **[`gpu-economics.json`](gpu-economics.json)** (Schema v1.1 — powering rent-vs-buy, payback, and `$/1M` Open Token calculators across 7 tested GPU configurations; see **[`MULTI-GPU-RANKING.md`](models/qwen4/MULTI-GPU-RANKING.md)**).

For automated demand-driven GPU fleets (such as **Jerry** + **Arca Token Farm**):
- **[`jerry-pools.json`](jerry-pools.json)** — Machine-readable 5-tier pool policy (`qwen4-fast`, `qwen4-swarm`, `qwen4-eco`, `qwen4-vision`, **`qwen4-voice`** for sub-100ms [Pipecat Voice AI](models/qwen4/client-profiles/pipecat/README.md)), exact Vast.ai SKU filter queries, dynamic-headroom scaling, zero-cold-start (`min_anchor_gpus=1` + Warm Standby `N+1`), and credit-pool guardrails.
- **[`canaries.json`](canaries.json)** + **[`tools/worker-images/`](tools/worker-images/README.md)** — Deterministic 3-prompt admission & stealth health canary gate (`canary_runner.py`) plus pre-baked multi-arch (`sm_80;sm_89;sm_120`) Strata & SGLang OCI worker build specs (`< 120 s` time-to-ready).

Coding agents and benchmark leaderboards (such as [Realism-Bench](https://realism.automagik.si)) can resolve all feeds directly from `https://raw.githubusercontent.com/namastex888/inference-recipes/dev/{recipes,gpu-economics,jerry-pools,canaries}.json`.

---

## Live Metrics TUI — `vllm-scope`

Explore **all ~70 vLLM `/metrics`** live from any local or remote server (**zero Prometheus, zero Grafana**) — real-time sparklines, P50/P95/P99 latency tables, speculative-decoding per-position decay bars, KV & prefix cache analytics, automatic plain-English diagnostics, and a searchable Metrics Explorer:

```bash
uv run --project tools/vllm-scope vllm-scope http://127.0.0.1:8000
```

Or run from anywhere via `uvx` without cloning:
```bash
uvx --from "git+https://github.com/namastex888/inference-recipes.git#subdirectory=tools/vllm-scope" \
  vllm-scope https://your-vllm-server:8000
```

See [tools/vllm-scope/README.md](tools/vllm-scope/README.md) for keybindings and options.

---

## Repository Layout

```text
inference-recipes/
├── deploy.sh                         # Top-level 1-command launcher (--model <name> ...)
├── recipes.json                      # Public 3DMark-style Recipe Catalog
├── gpu-economics.json                # Schema v1.1 multi-GPU throughput, watts & $/1M feed
├── jerry-pools.json                  # Dynamic 4-tier GPU pool policy & Vast.ai SKU filters
├── canaries.json                     # Deterministic 3-prompt admission & health canary spec
├── CONTRIBUTING.md                   # Rules & checklist for adding GPU rigs or model families
├── tools/
│   ├── vllm-scope/                   # Interactive Textual TUI for live local/remote vLLM /metrics
│   └── worker-images/                # Pre-baked SM80/89/120 OCI worker Dockerfiles & canary CLI
└── models/
    ├── inkling2-mini/                # Inkling-2-Mini NVFP4 + SM89 patches, overlays, capacity & bench
    │   ├── deploy.sh
    │   ├── capacity.py
    │   ├── bench.py
    │   ├── patches/vllm-sm89/
    │   ├── plugins/{conv-tail-fix,sm89-opt}/
    │   ├── client-profiles/omp/
    │   └── gpus/<gpu-slug>/
    └── qwen4/                        # Qwen4-35B-A3B Strata q4_lite, SGLang NVFP4 SM89 & llama.cpp recipes
        ├── deploy.sh
        ├── bench.py
        ├── patches/{sglang-sm89,strata-w24}/
        ├── client-profiles/omp/
        └── gpus/<gpu-slug>/
```

## License

Apache-2.0. Model weights and engine licenses remain governed by their respective upstream repositories.
