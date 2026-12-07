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
   - **Full 9-Model Commercial Decision Model Shootout:** See [`models/decision-routers/BENCHMARKS.md`](../../../decision-routers/BENCHMARKS.md) (`karpo-decision-31B` `98.3%`, **`adjudex-4b-v7` `95.0%/96.7%` at `28.2 ms`**, **`d3.1-nano` `95.0%` in `4.4 GiB`**).

---

## 5. 5-Domain Specialist Ceiling, Zero-Truncation Thinking & 1-GPU Power-Trio (`2026-12-07`)

> **Motivation:** Measure the real compound intelligence ceiling achievable on **1× `RTX PRO 6000 96GB`** using strictly commercial-safe (`Apache-2.0`) `35B–40B` models routed by a `<30 ms` Decision Model — without renting multi-GPU `600B–2.8T` clusters.

### 5.1 Zero-Thinking-Truncation Proof (`--reasoning-budget 2560`)
On the exact same `Qwen4-35B-A3B` (`UD-Q4_K_XL`, `max_tokens=4096`) across `40` Official AllenAI `IFBench` prompts:
- **Without graceful `</think>` closure:** `20 / 40` (`50%`) responses exhausted `max_tokens` inside `<think>` and returned empty answers → **`22.5%` strict / `25.0%` loose**.
- **With `--reasoning-budget 2560` graceful closure:** **`0 / 40` (`0%`) empty truncations** → **`37.5%` strict (`+15.0 pp`) / `45.0%` loose (`+20.0 pp`)** at zero extra weight cost!

### 5.2 Apples-to-Apples 5-Domain Shootout (`llama-server` SM120, BF16 KV, `temp=0`, `0` Thinking Truncations)

| Arm / Specialist (`100% Apache-2.0`) | VRAM (`PRO 5000`) | Decode/slot (`c=6`) | **D1 Official IFBench-40** *(strict / loose)* | **D2 Unfold Voice PT-77** *(expr / CJK)* | **D3 Cold Prose-16** *(clean / em-dash)* | **D4 Hard STEM-16** | **D5 Coding-12** *(exec unit tests)* | **5-Domain Mean** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen4-35B-A3B Base`** (`UD-Q4_K_XL`) | `24.9 GiB` | `55–88 tok/s` | `37.5%` / `45.0%` | `91.2` *(1 real CJK)* | `18.8%` *(`15.34/1k`)* | `93.8%` (`15/16`) | `83.3%` (`10/12`, `2,755 tok`) | **`64.9%`** |
| `Qwen4 + Pi-Agent-LoRA v2.0` (`jamesarslan`) | — | — | `37.5%` / `45.0%` | `88.9` *(`-2.3` reg.)* | `18.8%` | `93.8%` (`15/16`) | *rejected* | — |
| `Qwen4 + Multilingual-Fix v3.1` (`LPFchan`, `lm_head`) | — | — | `32.5%` / `47.5%` | `88.6` *(`0` CJK)* | `18.8%` | `93.8%` (`15/16`) | *superseded* | — |
| **🏆 `Qwen4 + AntiSlop 0.75`** (`Sypher760`, `16.7 MB`) | `~24.9 GiB` | `~60–90 tok/s` | `35.0%` / `37.5%` | **`91.8`** *(`0` CJK)* | **`100.0%`** *(`0.00/1k`)* | **`100.0%`** (`16/16`) | **`91.7%`** (`11/12`, **`1,346 tok`!**) | **`83.7%`** |
| **🏆 `RecursiveSI/flint-v1.1`** (`NVFP4`, `2.5B` active) | **`23.6 GiB`** | **`91–123 tok/s`** | **`72.5%` / `72.5%`** *(`+35.0 pp`!)* | `77.2` *(weak PT-BR)* | `68.8%` *(`1.72/1k`)* | `93.8%` (`15/16`) | `75.0%` *(`rb=2560`)* / `83.3%` *(`rb=4800`, `4,796 tok`)* | **`79.1%`** |
| **🚀 1-GPU Power-Trio (`model: "alex"`)** *(routed by `adjudex-4b-v7`)* | **`55.6 GiB` total** *(`~40 GiB` BF16 KV free)* | — | **`72.5%`** *(Pool B)* | **`91.8`** *(Pool A)* | **`100.0%`** *(Pool A)* | **`100.0%`** *(Pool A)* | **`91.7%`** *(Pool A)* | **`91.2%`** *(~89–90% w/ router error)* |

### 5.3 Key Engineering Discoveries
1. **Exact Lossless BF16-in-NVFP4 Merge for `Sypher760/Qwen4-35B-A3B-AntiSlop-LoRA`:** All **`160 / 160`** AntiSlop target projections (`40×3` `mlp.shared_expert.{down,gate,up}_proj` + `10×4` `self_attn.{q,k,v,o}_proj` on layers `3,7,11,15,19,23,27,31,35,39`) reside in **`RadixArk/Qwen4-35B-A3B-NVFP4`'s unquantized `BF16` ignore list** across shards `6..10` of `11`. Merging `W_bf16 + 0.75 * (32/16) * (B @ A)` in `float32 -> bfloat16` on CPU takes **~15 seconds with zero re-quantization, zero calibration drift, and zero `--enable-lora` overhead** in SGLang!
2. **Why `AntiSlop 0.75` Improved Coding & STEM (`+8.3 pp` D5, `-51%` CoT tokens):** Suppressing verbose boilerplate inside `<think>` halved average coding completion tokens (`2,755 → 1,346 tok/prompt`) and latency (`35.4s → 18.2s`) while lifting executable pass@1 from `10/12 → 11/12` and Hard STEM from `15/16 → 16/16`.
3. **Why `Flint-v1.1` Complements Rather Than Replaces `Qwen4 + AntiSlop`:** `Flint-v1.1` crushes strict verifiable instruction-following (`72.5%` vs `37.5%` IFBench, `15` exclusive wins vs `1` for Qwen4, compact `905`-char outputs, `91–123 tok/s/slot` at `c=6`), but is weak on conversational PT-BR (`77.2` Unfold PT-77 — misidentified `"oi tá aí"` as Irish Gaelic) and over-thinks single-turn Python (`4,796` tok at `rb=4800`).
4. **Incompatible Format Note (`rico03/Qwen4-35B-A3B-Claude-Opus-Reasoning-Distilled`):** Uses Unsloth's custom 3D fused expert LoRA layout (`unsloth_fused_expert_lora` on `256` experts, `peft==0.22.0`), unsupported by `llama.cpp/convert_lora_to_gguf.py` and stock SGLang/vLLM LoRA — requires full BF16 merge (`~70 GB`) + re-quantization.
5. **Commercial Open-Weight Frontier License Audit (Next Tier Above `35B–40B`):**
   - **Blocked for commercial MaaS:** `MiniMaxAI/MiniMax-M3.1-Flash` (non-commercial license only); `Qwen/Qwen3.8-Flash-Next` (`Qwen Community 1.0` Clause 2 restricts MaaS / AI Work Assistants).
   - **Clean commercial candidates (`AA v5.0.2 > 25`, excluding Kimi 2.8T):** `Amazon-FMR/Ergo` (`1.1T` MXFP4, `AA v5 = 38`, free MaaS `<$20M/yr`), `tencent/Hy4` (`774B`, `AA v5 = 35`, free MaaS `<$50M/yr`; `Hy4-preview` Apache-2.0), `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`763B / 8B in 16B out`, **MIT**, `AA v5 = 32.6`), `thinkingmachines/Inkling-2-Small` (`594B / 17B`, **Apache-2.0**, `AA v5 = 31`), `zai-org/GLM-5.3-Flash` (`321B / 18B`, **MIT**, `AA v5 = 28`).

### 5.4 Live Production End-to-End Receipt (`1x RTX PRO 6000 96GB production node`, `model: "alex"` Gateway `:8205`)
Deployed on a single production `1× RTX PRO 6000 Max-Q 96GB` (`93,762 / 97,887 MiB` VRAM, `3,488 MiB` free):
- **`:8000` Pool A:** Lossless CPU-merged `Qwen4-35B-A3B-AntiSlop-0.75-NVFP4` (`SGLang 1.0`, `--mem-fraction-static 0.56` → `783,040` Pure BF16 KV tokens + `450` Mamba slots, `90` concurrent reqs)
- **`:8001` Pool B:** `RecursiveSI/flint-v1.1-NVFP4` (`llama-server` SM120, `6` slots, `--reasoning-budget 2560`, `23.3 GiB` VRAM)
- **`:8200` Router:** `newsbang/adjudex-4b-v7` (`flash-linear-attention 0.6.1`, `8.58 GiB` VRAM, `p50 = 89.4 ms`, `p95 = 105.0 ms`)
- **`:8205` Unified Gateway (`model: "alex"`):** 4-class intent routing (`strict_if_constraints` `p >= 0.25` → Pool B; `math_stem`/`coding_swe`/`prose_chat_voice` + multi-turn session hysteresis + tools + vision → Pool A) with chunked SSE pass-through (`TTFT = 225.3 ms`).

| Live E2E Metric (`model: "alex"` `:8205`) | Solo `Qwen4-35B-A3B Base` | **LIVE Routed `model: "alex"`** | Live Router Accuracy (`84` prompts) |
|---|---:|---:|---:|
| **D1 Official IFBench-40 (strict)** | `37.5%` (`15/40`) | **`67.5%` (`27/40`, `0` trunc)** (`+30.0 pp`) | `95.0%` (`38/40` → Flint) |
| **D3 Cold Prose-16 (clean)** | `18.8%` (`15.34` em-dash/1k) | **`100.0%` (`16/16`, `0.00` em-dash/slop)** (`+81.2 pp`) | `100.0%` (`16/16` → Qwen4) |
| **D4 Hard STEM-16** | `93.75%` (`15/16`) | **`93.75%` (`15/16`)** | `100.0%` (`16/16` → Qwen4) |
| **D5 Coding-12 (exec unit tests)** | `83.33%` (`10/12`) | **`83.33%` (`10/12`)** | `100.0%` (`12/12` → Qwen4) |
| **4-Domain Live Mean (`D1, D3, D4, D5`)** | `58.35%` | **`86.15%` (`+27.80 pp` real E2E!)** | **`97.6%` (`82/84`, `0%` FP!)** |

*Edge Companion (`2x RTX 5090 32GB production voice node` GPU 0 `:8201`):* `vllm-sr/d3.1-nano` (`4.19 GiB` VRAM, **`29.0 ms`** w/ `flash-linear-attention`) deployed live alongside Strata Voice (`:8000`) and Drama 3 INT4 TTS (`:8102`).

### 5.5 Multimodal Prefix-Cache Rescue (`SGLang #55182 HEAD` + `#55858` + `#55449` + `#52703` Backport)
Upgrading Pool A (`:8000`) to `SGLang #55182` HEAD (`#55370` SM120 GDN 8-col + `#55371` SM120 QSA direct KV pool) + `#55858` (`hidden_size=2048` PLE Triton fusion) + `#55449` (tool-call streaming) + surgical `#52703` backport (`bind_multimodal_cache_namespace()` preserves `cache_salt` when all image spans embed their full 248-bit SHA-256 `pad_values`) eliminated unseen-image Radix wipeouts (`568,384` BF16 KV tokens, `326` Mamba slots, `11.5 GiB` VRAM free):
- **Live gateway verification (`https://llm.automagik.si/v1`, `alex-bench-nvfp4`):** `T2 (+unseen png1)` **`0.0% → 91.3%`** (`2,368/2,595`, `638 ms`), `T3 (+png1+text)` **`88.5% → 95.6%`** (`2,560/2,677`, `582 ms`), `T4 (+png1+unseen png2)` **`0.0% → 95.0%`** (`2,624/2,763`, `677 ms`), `T5 (repeat)` **`99.6%`** (`593 ms`), plus `0%` cross-image leak verified on independent anti-collision probe (`T6`).
