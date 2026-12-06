# Recipe Card — Qwen4-35B-A3B Agentic Swarm Winner (`strata-swarm-6x131k-pipedmtp`)

> **Recipe ID:** `qwen4-35b-a3b/rtx-4060-ti-16gb-x2/strata-swarm-6x131k-pipedmtp`  
> **Leaderboard Badge:** `Strata v0.2.28 · UD-IQ4_XS · Q4_0 KV · 6×131K · 2× RTX 4060 Ti 16GB`  
> **Machine-Readable Catalog:** [`recipes.json`](../../../../recipes.json) · **Profile Env:** [`profile-strata-swarm-6x131k-pipedmtp.env`](profile-strata-swarm-6x131k-pipedmtp.env)

Current **daily-driver & Realism-Bench v2.0 champion** for consumer `2× 16 GB` GPUs: keeps **`6 × 131,072 = 786,432` KV tokens resident in VRAM** alongside **`99.5%` (`10,186/10,240`) of MoE experts**, a **`12 GiB` host-RAM conversation prefix cache**, and adaptive **native `Q4_0` MTP + suffix-draft** speculative decoding. Scales seamlessly from **`124–205 tok/s`** solo coding to **`293–300.4 tok/s`** across 5–6 live parallel agents at **`$0.020`** electricity per Realism-Bench v2.0 scene.

---

## Model & Serving Configuration Card

| Field | Specification |
|---|---|
| **Base Model** | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B total / 3.8B active MoE · 40 hybrid layers: 30 Gated DeltaNet + 10 Qwen Sparse Attention · 256 routed experts top-10 + 1 shared · 20B PLE n-gram table) |
| **Inference Engine** | Official [`Niko1221/Strata`](https://github.com/Niko1221/Strata) `v0.2.28` (`f60fcb3`, engine `0.1.75.0`) + deferred-commit CUDA graph eviction leak fix ([`namastex888/Strata@official-fix/evict-deferred-batch-graphs`](https://github.com/namastex888/Strata/tree/official-fix/evict-deferred-batch-graphs)), built with `-DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_ARCHITECTURES=89` |
| **Trunk Weights Quantization** | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) **`UD-IQ4_XS`** (Unsloth Dynamic 4-bit: routed MoE experts in `IQ4_XS` ~4.25 bpw; attention, GDN, norms, and router preserved in `Q6_K`/`Q8_0`/`BF16`; zero Q3/Q2 overquantization; byte-exact 40-layer slice + `--compat-bf16` native pack) |
| **20B PLE N-Gram Table** | `UD-IQ4_XS` shard 2 (`Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`) pinned **100% in host RAM** (`--ple-io ram`, zero SSD paging) |
| **KV Cache** | **`q4_0`** quantized KV — **`6 slots × 131,072 = 786,432` VRAM KV tokens** + **`12,288 MiB` host-RAM conversation prefix cache** (`4` parked slots, `92.85–99.4%` reuse) |
| **Speculative Decoding** | Native **`Q4_0` MTP** (`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` packed with `--experts q4_0` + `40.5K` EN/code `draft_vocab_en.bin`) + **Suffix Lookup (`lookup: 3`)** · `--spec 6` (`spec: 8`, `mtp_max: 6`) · `--spec-min-p 0.35` · `STRATA_PIPED_MTP=1` · `STRATA_BATCH_SELF_COMMIT=0` |
| **Multi-GPU Parallelism** | Pipeline split across `2× RTX 4060 Ti 16GB` (Ada SM89, no P2P) · `--gpu 0,1 --layer-split 20 --split-device 1 --batch-mtp --batch-groups 2` (2 pipelined groups of 3 slots; GPU 0 layers `0..19`, GPU 1 layers `20..39` + MTP on faster PCIe Gen4 x8 card) |
| **Expert Residency & VRAM** | **`10,186 / 10,240` (`99.47%`) experts resident in VRAM** (`16,552 MiB` expert cache, **`99.8–100.0%` hit**) · GPU 0: `14,684 / 16,380 MiB` (`1,317 MiB` free) · GPU 1: `15,800 / 16,380 MiB` (`198 MiB` free) · Idle `~8–9 W/GPU` |
| **Vision** | Text-only (for Native Qwen4 Vision swarms on `2× 16 GB`, see [`sglang-swarm-vision-hicache-s16`](profile-sglang-swarm-vision-hicache-s16.env)) |
| **Client Agent Harness** | `omp` Zero-Compaction Swarm — [`models.yml`](../../client-profiles/omp/models.yml) (`contextWindow: 131072`, `maxTokens: 49152`, `defaultLevel: high`, `thinkingFormat: openai`) + [`config.yml`](../../client-profiles/omp/config.yml) (`thresholdPercent: 85`, `midTurnEnabled: true`, `softRequestBudget: 12`, `supersedeReads: true`, `dropUseless: true`) |

---

## Verified Real-World Agentic Capacity (`2× RTX 4060 Ti 16GB`)

| Workload | Concurrency | Measured Speed | Notes |
|---|---:|---:|---|
| **Free-Form Chat (EN / PT-BR)** | `c=1` | `95.9` / `82.7 tok/s` | Higher token entropy (`~40–42%` MTP accept); PT-BR drops due to EN/code-only `draft_vocab_en.bin` |
| **New Code Generation (EN, `--effort high`)** | `c=1` | **`124.1 – 124.4 tok/s`** | `60.6–63.2%` MTP acceptance with `--spec 6` |
| **Code Editing (w/ Suffix Lookup `lookup: 3`)** | `c=1` | **`145 – 205 tok/s`** | Suffix-draft acceptance reaches `75–93%` on existing codebases |
| **Live Parallel Agent Swarm** | `c=5..6` | **`292.9 – 300.4 tok/s`** | **`48 – 63 tok/s` per agent** with **`327,617+` live KV tokens in VRAM** (`0` queueing, `0` OOM) |
| **Realism-Bench v2.0 (`r-rain-window`, `--effort high`)** | `1 Lead + 4 subagents` | **`145.8 tok/s` E2E wall** | **100% Gate PASS**, `207.7 FPS`, `det=0.00`, **`41.6 min`** (`2.43×` faster than baseline), **`92.85%`** cache hit, **`136.28 Wh` (`$0.020`)** |

---

## Copy-Paste Prompt for Your Coding Agent

Paste the block below directly into **Claude Code, Codex, OMP, or Antigravity** to reproduce this exact local inference setup on your own machine:

```text
Set up the verified Qwen4-35B-A3B consumer-GPU agentic swarm recipe from namastex888/inference-recipes:
- Recipe ID: qwen4-35b-a3b/rtx-4060-ti-16gb-x2/strata-swarm-6x131k-pipedmtp
- Machine-readable spec: https://raw.githubusercontent.com/namastex888/inference-recipes/dev/recipes.json
- Full guide: https://github.com/namastex888/inference-recipes/blob/dev/models/qwen4/README.md

Steps to execute (adapt GPU indices, CUDA arch, and paths to my machine):
1. Clone https://github.com/namastex888/inference-recipes.git.
2. Build official Strata v0.2.28 with our deferred-commit CUDA graph eviction fix:
   git clone -b official-fix/evict-deferred-batch-graphs https://github.com/namastex888/Strata.git strata
   cmake -B strata/build-q4lite -S strata/engine -G Ninja -DCMAKE_BUILD_TYPE=Release \
     -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=<my_sm_arch>
   cmake --build strata/build-q4lite --target strata -j
3. Download unsloth/Qwen4-35B-A3B-GGUF (UD-IQ4_XS/* + MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf), run
   qwen4_split_gguf.py, iq_pack.py --compat-bf16, qwen4_mtp_rt.py --experts q4_0, copy
   draft_vocab_en.bin, and generate the neutral 40x256 expert profile per models/qwen4/README.md.
4. Launch the 6x131K adaptive swarm profile:
   ./deploy.sh --model qwen4 --profile strata-swarm-6x131k-pipedmtp \
     --strata-dir ./strata --strata-data-dir /data/qwen4-strata \
     --ple-gguf /data/qwen4-gguf/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
5. Configure my coding harness using models/qwen4/client-profiles/omp/{models.yml,config.yml}
   (contextWindow: 131072, maxTokens: 49152, defaultLevel: high, thresholdPercent: 85, midTurnEnabled: true).
6. Verify live /metrics and /metrics/prometheus (10,186/10,240 experts resident, 6 slots x 131K Q4_0 KV)
   and run a smoke completion before handing back the endpoint.
```

---

## Reproducing the Realism-Bench v2.0 Submission

```bash
realism-bench run --all --sequential --headless \
  --suite 2.0 \
  --harness omp \
  --profile qwen4 \
  --model Qwen/Qwen4-35B-A3B \
  --effort high \
  --local \
  --recipe qwen4-35b-a3b/rtx-4060-ti-16gb-x2/strata-swarm-6x131k-pipedmtp \
  --metrics-url http://127.0.0.1:8000/metrics/prometheus \
  --power-cmd "nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits" \
  --submit
```

*(Short unique suffix `--recipe strata-swarm-6x131k-pipedmtp` also resolves directly against [`recipes.json`](../../../../recipes.json). To attach the recipe card retroactively to an already-submitted run without re-uploading media: `realism-bench submit <run-id> --recipe strata-swarm-6x131k-pipedmtp --patch`. Monitor live decode throughput, slot utilization, VRAM, watts, and request history at `http://127.0.0.1:8000/#monitor` or via `uv run --project tools/vllm-scope vllm-scope http://127.0.0.1:8000`.)*
