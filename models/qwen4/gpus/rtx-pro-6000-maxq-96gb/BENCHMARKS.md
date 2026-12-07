# Benchmarks: Qwen4-35B-A3B on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q 96GB (SM120)

> **Machine-Readable Catalog:** [`recipes.json`](../../../../recipes.json) · **Economics Feed:** [`gpu-economics.json`](../../../../gpu-economics.json)  
> **Multi-GPU Ranking:** [`MULTI-GPU-RANKING.md`](../../MULTI-GPU-RANKING.md)

## Hardware & Environment
- **GPU:** `1× NVIDIA RTX PRO 6000 Blackwell Max-Q` (`97,887 MiB` GDDR7 ECC, Compute Capability `12.0` / SM120, `280 W` TDP, `10.1 W` idle)
- **Measured Rental Rate (`2026-12-05`):** `$1.221/h` GPU base on Vast.ai (live Vast.ai floor `$1.000/h`, RunPod Community `$0.89/h`)
- **Engines Tested:** `SGLang 1.0 + PR #55182` (Native SM120 NVFP4, FP8 KV, `3,288,384` KV tokens + `976` Mamba slots in `94.5 GiB` VRAM), `Strata v0.2.28` (`build-w24`, `UD-IQ4_XS` + `Q4_0` MTP, `STRATA_PIPED_MTP=0`), and `tqLLM 2.0.0` (`tqserve`, `UD-IQ4_XS`)
- **Workload:** Coding prompt (`temperature=1.0`, `reasoning_effort=high`, `512` output tokens/stream, cache-busting nonces) + JSON greedy (`temperature=0.0`) + `7,281`-token prefill TTFT + `200 ms` `nvidia-smi` power telemetry

---

## 1. SGLang 1.0 Native SM120 NVFP4 (`c=1..128` — All-Time Throughput, `$/1M` & Energy Champion)

Flags: `--model-path RadixArk/Qwen4-35B-A3B-NVFP4 --tp 1 --kv-cache-dtype fp8_e4m3 --mamba-ssm-dtype bfloat16 --mem-fraction-static 0.90 --context-length 131072 --max-running-requests 128 --trust-remote-code --chat-template .../tokenizer-compat/chat_template.jinja --disable-multimodal` (`SGLANG_ENABLE_JIT_DEEPGEMM=0` on CUDA 12.8 host image; `SGLANG_QSA_TRITON_PACKED=1`).

| Wave | Concurrency | Total Out Tokens | Wall (s) | Aggregate E2E tok/s | Per-Stream Decode tok/s | MTok / hr | Avg / Peak GPU W | Peak VRAM | Temp | Saturated `$/1M` (`$1.221/h`) | Energy (`Wh/1M`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Prefill `7.3K`** | 1 | `7,281` in | `0.684` TTFT | **`10,646.7 tok/s`** | — | — | — | `94,488 MiB` | — | — | — |
| `c=1` *(decode)* | 1 | 512 | *(cold JIT)* | — | **`175.4`** | — | `254.8 W` pk | `94,488 MiB` | `66 °C` | — | — |
| **`c=16`** | 16 | 8,192 | `5.11` | **`1,601.8`** | **`110.1`** | `5.77` | `263.8 / 286.3 W` | `94,488 MiB` | `63 °C` | `$0.2117` | `45.7 Wh` |
| **`c=32`** | 32 | 16,384 | `6.13` | **`2,673.7`** | **`86.6`** | `9.63` | `272.6 / 280.7 W` | `94,488 MiB` | `66 °C` | `$0.1269` | `28.3 Wh` |
| **`c=64`** | 64 | 32,768 | `8.22` | **`3,985.5`** | **`65.6`** | `14.35` | `276.0 / 280.2 W` | `94,488 MiB` | `70 °C` | `$0.0851` | `19.2 Wh` |
| **`c=128`** | **128** | **65,536** | **`12.35`** | **`5,306.7`** *(`5,519.8` dec)* | **`43.1`** | **`19.10`** | **`276.1 / 281.8 W`** | `94,732 MiB` | `74 °C` | **`$0.0639`** *(`$0.052` @ `$1.00/h` / `$0.047` @ `$0.89/h`)* | **`14.5 Wh`** (`$0.0022` @ `$0.15/kWh`) |

> **Why it crushes 32 GB GPUs by `4.27×`:** With `23.4 GiB` NVFP4 weights leaving `~68 GiB` purely for `976` Mamba slots + `3.28M` FP8 KV tokens, all 128 streams run simultaneously in one NVFP4 Tensor Core batch — still well above `30 tok/s` per stream (`43.1 tok/s`) with only `276 W` board draw!

---

## 2. Strata `v0.2.28` (`build-w24`, `UD-IQ4_XS` + `Q4_0` MTP, `STRATA_PIPED_MTP=0`) & `tqLLM 2.0.0`

| Engine & Workload | Concurrency | Wall (s) | Aggregate E2E tok/s | Per-Stream Decode tok/s | Avg / Peak GPU W | Peak VRAM | Temp | Saturated `$/1M` (`$1.221/h`) | Energy (`Wh/1M`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Strata `7.3K` Prefill** | 1 | `1.067` TTFT | **`6,823.5 tok/s`** | — | — | `25,636 MiB` | — | — | — |
| **Strata `c=1` JSON (`t=0.0`)** | 1 | `1.14` | **`447.2`** | **`481.0`** | `244.8 / 255.2 W` | `25,636 MiB` | `45 °C` | `$0.7584` | `152.1 Wh` |
| **Strata `c=1` Code (`t=1.0`, `high`)** | 1 | `1.58` | **`323.7`** | **`340.0`** | `177.4 / 272.1 W` | `25,636 MiB` | `44 °C` | `$1.0478` | `152.2 Wh` |
| **Strata `c=6` Swarm (`t=1.0`, `high`)** | 6 | `5.56` | **`552.2`** | **`98.9`** | `235.4 / 254.2 W` | `25,782 MiB` | `49 °C` | `$0.6142` | **`118.4 Wh`** |
| **Strata `c=12` (`t=1.0`, `high`)** | 12 | `13.20` | `465.6` | `41.1` | `207.8 / 218.4 W` | `26,206 MiB` | `53 °C` | `$0.7285` | `124.0 Wh` |
| **Strata `c=24` (`t=1.0`, `high`)** | 24 | `24.83` | `494.9` | `21.6` | `230.8 / 239.7 W` | `26,664 MiB` | `65 °C` | `$0.6853` | `129.5 Wh` |
| **`tqLLM 2.0.0` `c=1` JSON (`t=0.0`)** | 1 | `1.59` | `322.2` | `343.0` | `141.2 / 198.7 W` | `22,144 MiB` | `62 °C` | `$1.0526` | `121.7 Wh` |
| **`tqLLM 2.0.0` `c=1` Code (`t=1.0`)** | 1 | `3.62` | `141.5` | `146.1` | `161.3 / 199.1 W` | `22,144 MiB` | `62 °C` | `$2.3963` | `316.6 Wh` |

---

## 3. SGLang 1.0 + `RadixArk/Qwen4-35B-A3B-Dflash2` Speculative Decoding (`Pure BF16 KV` + **Radix Cache ON**, `2026-12-07`)

> **License Audit Note:** As of `2026-12-07`, the `RadixArk/Qwen4-35B-A3B-Dflash2` Hugging Face card omits an explicit `license:` metadata tag. Treat DFlash2 receipts below as **internal engineering benchmarks** until upstream confirms Apache-2.0 / MIT licensing for commercial production.

**Flags tested (matched Pure BF16 KV, `65,536` ctx, `--mem-fraction-static 0.80`, `--schedule-policy lpm`, clean CUDA 13.0 toolkit headers):**
- **Baseline:** `--model-path RadixArk/Qwen4-35B-A3B-NVFP4 --kv-cache-dtype bfloat16 --mamba-ssm-dtype bfloat16` (`1,388,160` BF16 KV tokens, `800` Mamba slots / `160` max reqs)
- **DFlash2 (Radix ON):** Baseline + `--speculative-algorithm DFLASH --speculative-draft-model-path RadixArk/Qwen4-35B-A3B-Dflash2 --speculative-dflash-block-size 8 --speculative-draft-kv-cache-dtype bf16 --speculative-use-block-verification` (`1,204,608` BF16 KV tokens, `297` Mamba slots)

### 3.1 Verified Compatibility with SGLang Unified RadixAttention (`12,602`-Token Prefix Test)
Contrary to RadixArk's evaluation script (which passed `--disable-radix-cache`), **DFlash2 works cleanly WITH SGLang Unified RadixAttention enabled (`--schedule-policy lpm`):**
- **Baseline Radix ON:** `cached_tokens = 12,544 / 12,602` (`99.54%` hit), cold TTFT `1,500.7 ms` → warm TTFT `536.7 ms`
- **DFlash2 Radix ON:** `cached_tokens = 12,544 / 12,602` (`99.54%` hit), cold TTFT `730.5 ms` → warm TTFT **`114.6 ms`** (`4.7×` faster warm TTFT!)

### 3.2 Concurrency Sweep & Exact Crossover (`c=1..32`, 512-Token Coding + PT-BR/EN Mix)

| Concurrency & Mode | Baseline `NVFP4 + BF16 KV` *(per-stream / agg)* | **DFlash2 + `NVFP4 + BF16 KV`** *(per-stream / agg)* | Accept Len (`AL`) | Speedup *(per-stream / agg)* | Energy Delta (`Wh/1M`) | Winner |
|---|---:|---:|---:|---:|---:|---|
| **`c=1` (`think=off`)** | `180.3` / `176.6 tok/s` (`367.7 Wh/1M`) | **`332.3`** *(pk `406.4`)* / **`333.5 tok/s`** (`189.6 Wh/1M`) | `2.98` *(pk `4.33`)* | **`1.84×`** / **`1.89×`** | **`-48.4%`** | **DFlash2** |
| **`c=1` (`think=on`)** | `177.6 tok/s` | **`252.7`** / `200.5 tok/s` (`260.8 Wh/1M`) | **`3.90`** | **`1.42×`** | **`-59.7%`** | **DFlash2** |
| **`c=4` (`think=off`)** | `147.4` / `560.6 tok/s` (`117.8 Wh/1M`) | **`217.0`** / **`787.6 tok/s`** (`80.3 Wh/1M`) | `3.39` | **`1.47×`** / **`1.40×`** | **`-31.8%`** | **DFlash2** |
| **`c=8` (`think=off`)** | `123.4` / `894.7 tok/s` (`72.9 Wh/1M`) | **`144.3`** / **`995.7 tok/s`** (`63.3 Wh/1M`) | `2.57` | **`1.17×`** / **`1.11×`** | **`-13.2%`** | **DFlash2** |
| **`c=8` (`think=on`)** | `122.3` / **`930.0 tok/s`** (`72.8 Wh/1M`) | **`135.4`** / `920.6 tok/s` (`71.7 Wh/1M`) | `2.73` | **`1.11×`** / `0.99×` | `-1.5%` | **Tie / Crossover** |
| **`c=16` (`think=off`)** | `101.6` / **`1,468.8 tok/s`** (`43.0 Wh/1M`) | **`116.4`** / `1,450.5 tok/s` (`41.0 Wh/1M`) | `3.23` | **`1.15×`** / `0.99×` | **`-4.8%`** | **DFlash2 (latency)** |
| **`c=32` (`think=off`)** | **`78.0`** / **`2,390.4 tok/s`** (`28.1 Wh/1M`) | `77.7` / `2,100.7 tok/s` (`32.6 Wh/1M`) | `3.35` | `1.00×` / `0.88×` | `+15.9%` | **Plain NVFP4** |

> **Deployment Rule (SM120 CUDA 13 Gotcha + Crossover):**
> 1. **Crossover:** Enable **DFlash2** for interactive coding & agent swarms (`c=1..16`, up to `1.84×` faster single-stream & `-48.4%` Wh/1M). Use **plain SGLang NVFP4** for high-concurrency API pools (`c>=32`, higher aggregate throughput & `2.7×` more Mamba slots).
> 2. **CUDA Header Pinning:** On `nvidia/cuda:13.0` containers with `nvidia-cu13` (`13.5`) PyPI wheels installed, set `CUDA_HOME=/usr/local/cuda` and keep `/usr/local/cuda/bin` ahead of `nvidia/cu13/bin` (with `CPATH` unset) so FlashInfer's sliding-window (`use_swa_True`) & sampling JIT kernels compile cleanly without `CUDA compiler and CUDA toolkit headers are incompatible`.

---

## 4. Prefix-Cache Hygiene, Multi-LoRA Limits & Zero-Token Auto-Router Receipts (`2026-12-07`)

1. **Token-5 Effort Switch Bug & Immutable-Prefix Fix (Live Verified on SGLang `1.0.0`, `4,493`-Token Prefix):**
   - Qwen4's stock `tokenizer-compat/chat_template.jinja` writes `Reasoning effort is set to {effort}.` at **token ~5**. Switching `effort=high → low` via `chat_template_kwargs` dropped Radix cache hits from **`99.7%` (`4,480/4,493`) to `0.0%` (`0/4,493`)** (`+150 ms` re-prefill tax).
   - **Fix (Immutable-Prefix + Tail-Control):** Pin the system header $H_0$ to constant `effort=high` + canonical sorted tool superset and emit turn-level effort/role directives in the user tail → **`97.7%–99.2%` (`4,480/4,515`) Radix cache hits** across `off / low / high / xhigh` switches!
2. **SGLang `1.0.0` `--enable-lora` on `qwen4_moe` GDN Layers (Negative Empirical Proof):**
   - Attempting `--enable-lora` on `Qwen4-35B-A3B-NVFP4` with full-layer GDN adapters (`Pi-Agent-LoRA v2.0`, `qwen4-decision-lora`, `Ungarbled-LoRA`) fails deterministically in `sglang/srt/lora/utils.py:296` with `NotImplementedError: get_hidden_dim not implemented for in_proj_qkv` / `in_proj_b`.
   - Furthermore, modifying early attention/GDN layers (`j = 0`) mathematically invalidates cross-adapter KV + 30-layer GDN states (`61.4 MiB` per hybrid checkpoint). Serve full-layer specialists as **separate merged NVFP4 pools behind session hysteresis**; only **`lm_head`-only adapters** (`j = 40`, e.g., `LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA`, `17.7 MiB`) preserve `100.0%` exact KV+GDN+MTP sharing via a sampling-time multi-head output patch.
3. **Single-Forward-Pass 0-Token Auto-Router (`hindsight-ai/hs-decide-1-flash`, `0.8B` Apache-2.0, Live GPU Receipt):**
   - Evaluated on `20` bilingual EN+PT routing cases (`4` specialist classes: voice-fast / coding-agent / deep-reasoner / ptbr-empathy) in both standard and shuffled option orders:
   - **Accuracy:** **`95.0%`** standard · **`95.0%`** shuffled · **`100.0%` option-order invariance (`20/20`)** · **Brier score `0.034`**
   - **Latency & Footprint:** **`p50 = 41.5 ms`**, **`p95 = 49.0 ms`** (reference PyTorch without `causal_conv1d`/`flash-linear-attention`; `<15 ms` with fused kernels), **`2,090 MiB` VRAM**.
