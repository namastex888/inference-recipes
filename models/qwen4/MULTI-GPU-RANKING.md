# Qwen4-35B-A3B Multi-GPU Benchmark & Economics Ranking (9 GPU Configs)

> **Machine-Readable Economics Feed (Schema v1.2):** [`gpu-economics.json`](../../gpu-economics.json)  
> **Machine-Readable Recipe Catalog:** [`recipes.json`](../../recipes.json)  
> **Updated:** `2026-12-06` · **Model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B total / 3.8B active MoE + 20B PLE n-gram table in host RAM)

In this catalog, **Open Tokens** refers strictly to tokens produced by open-weight models during inference (never a tradable crypto token). Every throughput, TTFT, and GPU power number below comes from direct end-to-end measurement (`200 ms` `nvidia-smi` telemetry, coding prompt at `temperature=1.0`, `reasoning_effort=high`, cache-busting nonces per request, zero overquantization below 4-bit).

---

## 2026-12-06 Live Silicon Roofline (`1,302 in / 384 out`, SGLang `v1.0.0`, `<=200 ms` Watts)

Apples-to-apples uncached API roofline across **Ampere `SM80`**, **Blackwell Workstation `SM120`**, and **Blackwell Datacenter `SM100`** on the exact same `1,302`-token prompt / `384`-token output workload:

| GPU · Config | Rate (`$/h`) | KV Cache | `c=1` User (`TTFT`) | Peak Batch (`c`) | Peak Output `tok/s` | Peak Total `tok/s` | Power (`W`) | Energy (`Wh / 1M out`) | `$/1M out` (`$/1M tot`) | Winner Role |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| **1× A100-SXM4-80GB** (`NVFP4` Marlin W4A16) | `$0.485` spot | **Pure BF16** (`1.23M`) | `104.5` (`160 ms`) | `c=141` (`20.5`/usr) | `2,210.0` | `9,706.6` | `375 W` | `47.1 Wh` | **`$0.0610`** (`$0.0139`) | **#1 Uncached API Cost King (w/ SM80 patch!)** |
| **1× RTX PRO 6000 96GB** (`NVFP4` SM120) | `$1.354` BR OD | **Pure BF16** (`1.59M`) | `168.3` (`84 ms`) | `c=160` (`22.7`/usr) | **`2,870.3`** | `12,607.3` | `428 W` | `41.4 Wh` | `$0.1310` (`$0.0298`) | **Brazil-First Prod Anchor (+30% > A100 + Native Vision!)** |
| **1× RTX PRO 6000 96GB** (`NVFP4` SM120) | `$1.354` BR OD | `FP8 E4M3` (`3.18M`) | `167.6` (`72 ms`) | `c=160` (`23.6`/usr) | `2,938.9` | `12,908.4` | `430 W` | `40.6 Wh` | **`$0.1280`** (`$0.0291`) | **Beats B200 spot on `$/1M` while On-Demand in Brazil!** |
| **1× RTX PRO 6000 96GB** (`FP8` block-128) | `$1.354` BR OD | **Pure BF16** (`1.24M`) | `159.3` (`81 ms`) | `c=128` (`23.5`/usr) | `2,477.4` | `10,881.8` | `395 W` | `44.3 Wh` | `$0.1518` | **8-bit MoE Baseline (`-13.7%` vs NVFP4, ~0% quality gain)** |
| **1× NVIDIA B200 180GB** (`NVFP4` SM100) | `$5.005` spot | **Pure BF16** (`3.55M`) | **`330.8`** (`33 ms`) | `c=256` (`51.9`/usr) | **`10,151.6`** | `44,707.1` | `943 W` | `25.8 Wh` | `$0.1370` | **Hyperscale Density Monster (`4.6×` A100 @ `51.9`/usr!)** |
| **1× NVIDIA B200 180GB** (`NVFP4` SM100) | `$5.005` spot | `FP8 E4M3` (`6.89M`) | `322.8` (`32 ms`) | `c=256` (`56.0`/usr) | **`10,814.2`** | **`47,499.4`** | `925 W` | **`23.8 Wh`** (`5.4` tot!) | `$0.1286` (`$0.0293`) | **All-Time Energy & Single-GPU Throughput Record** |
| **1× NVIDIA B200 180GB** (`FP8` block-128) | `$5.005` spot | **Pure BF16** (`3.20M`) | `314.6` (`37 ms`) | `c=256` (`45.1`/usr) | `8,767.0` | `38,507.7` | `954 W` | `30.2 Wh` | `$0.1586` | **Hyperscale FP8 Reference (`-13.6%` vs NVFP4)** |

### Key 2026-12-06 Architectural Findings
- **5-Point Quantization Curve (`Q4_0 KV` → `Pure FP16 KV` → `NVFP4 + Pure BF16 KV` → `FP8 + Pure BF16 KV` → `Full Unquantized BF16 TP=2`):** 4-bit weights (`NVFP4` / `UD-IQ4_XS`) paired with **Pure `BF16`/`FP16` KV** preserve **~100% of full unquantized `BF16 TP=2` intelligence** across Realism Mark v2.0, Unfold Voice/Memory, AIME 2025 32K (`88.3%` NVFP4 vs `90.0%` BF16), GPQA-Diamond 32K (`83.3%–84.3%` vs `82.8%` BF16), and IFBench 300 (`43.3%` vs `41.3%` BF16). **`Q4_0` KV** is the only material quality degrader (`-11 pts` Realism Mark, `-3.0` to `-5.3 pp` IFBench).
- **Pre-Compiled JIT Cold-Start Moat (`arca-alex-node`):** First-run Triton/Inductor/FlashInfer compilation consumes **`518.8 s`** (SM80), **`490 s`** (SM100), and **`476 s`** (SM120). Baking the `13 MB` SM80 + `31–90 MB` SM120 caches into `arca-alex-node` cuts warm boot to **`~44–100 s`** (`5–10×` faster!).

### Key 2026-12-07 Overnight Findings (DFlash2, Prefix-Cache Hygiene & Continuous Context Sweet Spot)
- **SGLang 1.0 + `RadixArk/Qwen4-35B-A3B-Dflash2` Crossover on `1× RTX PRO 6000 96GB` (Pure BF16 KV, `1.20M` tokens, Radix Cache ON!):**
  - Works 100% WITH Unified RadixAttention enabled (`12,544/12,602 = 99.5%` cache hit, warm TTFT `114.6 ms` vs `536.6 ms` baseline).
  - **Crossover rule:** DFlash2 wins **`c=1..16`** (`c=1`: **`332.3` vs `180.3 tok/s` = `1.84×`**, peaks `406.4 tok/s`, **`-48.4%` Wh/1M**; `c=4`: **`217.0` vs `147.4 tok/s`**, `-31.8%` Wh/1M; `c=8`: `995.7` vs `894.7` agg; `c=16`: `116.4` vs `101.6`/stream); plain SGLang NVFP4 wins **`c>=32`** (`2,390.4` vs `2,100.7` agg, `28.1` vs `32.6 Wh/1M`). *(Note: DFlash2 HF card currently lacks explicit `license:` metadata — verify before commercial production.)*
- **Token-5 Effort Cache Wipeout & Immutable-Prefix Fix (Live Verified):** Switching `reasoning_effort` in Qwen4's stock `chat_template.jinja` invalidates token ~5 (`99.7% → 0.0%` Radix hit). Pinning an immutable header $H_0$ (`effort=high` + sorted tool superset) and moving effort/role directives to the turn tail preserves **`97.7%–99.2%` Radix cache hit** across `off/low/high/xhigh`.
- **Context-Window Sweet Spot (`131K–256K` vs `1M`) + Zero-Truncated-Thinking Invariant:**
  - Empirical coding-agent telemetry (LangWatch, `287K` API calls / `873` compactions) shows context cost scales as **`C^2.55` (`R²=0.994`, `~6×` per doubling even at `95%` prompt caching)**, while `200K` captures **`94%`** of all repeat file touches (median `7,430` tokens back). Rather than wasting `20 GiB` BF16 KV on `1M`-context single sessions, pair a **`131K–256K` serving window** with **Verbatim-Tail Continuous Compaction (`30K–60K` preserved verbatim tail + `memory.decide 24/24`)** to eliminate the `2.37×` post-compaction fog (`41.9%` vs `17.7%` user corrections) and multiply concurrent sessions per GPU by `4×–8×`.
  - **Zero-Truncated-Thinking Rule:** Never run `enable_thinking=true` under tight `max_tokens` without a sampler-enforced graceful `</think>\n` closure at `75–85%` budget (`IFBench` `low/2048` dropped `104/300` prompts to empty replies — pure `Wh` waste!).
- **PT-BR Multi-STT Shootout (`1× PRO 6000`):** Full 4-engine + consolidator benchmark in [`models/stt-ptbr-multistt/BENCHMARKS.md`](../stt-ptbr-multistt/BENCHMARKS.md) (`Parakeet-TDT-0.6B-v3` `56.8 ms` / `0.81%` PT G.711 ITN-WER, `GigaAM-Multilingual-v2` `154.2 ms` / `0.60%` PT G.711 ITN-WER, 4-Way Constrained Consolidator **`0.00%` PT-BR ITN-WER** on 8 kHz G.711!).

---

## Executive Leaderboard — Best Measured Recipe per GPU Configuration (7.3K Coding Suite)

> **Reading the `$/1M` column honestly:** saturated output `$/1M` (`rent_usd_per_hr / (agg_e2e_tps × 3600 / 1e6)`) represents **100% continuous batch utilization**. Interactive solo coding or sporadic agent traffic sees higher effective cost due to idle time and prefill; use [`gpu-economics.json`](../../gpu-economics.json) with full prefill/cache-miss/idle modeling for rent-vs-buy and payback calculations.

| GPU Configuration | Arch · VRAM | Measured Vast.ai Rate *(Floor)* | Best Solo (`c=1` Code / JSON) | Best Agent Swarm (`c=6`) | Peak Batch E2E (`c`, per-stream) | `7.3K` Prefill | Saturated `$/1M out` *(Vast / Floor)* | Energy (`Wh / 1M out`) | Winner Role |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **1× RTX PRO 6000 Max-Q 96GB** *(280 W)* | SM120 · 96 GiB | `$1.221/h` *(`$1.00` Vast / `$0.89` RunPod)* | `340.0` / `481.0` *(Strata)* | `552.2` (`98.9`/s, Strata) | **`5,306.7 tok/s`** *(`c=128`, `43.1`/s, SGLang)* | **`10,647 tok/s`** | **`$0.064`** *(`$0.052` / `$0.047`)* | **`14.5 Wh`** (`$0.002`!) | **All-time Batch, Energy & `$/1M` King (`c=64..128+`)** |
| **1× RTX PRO 5000 48GB** *(300 W)* | SM120 · 48 GiB | `$0.609/h` *(`$0.607`)* | `303.9` / `413.2` *(Strata)* | `505.2` (`91.5`/s, Strata) | **`2,245.3 tok/s`** *(`c=32`, `75.5`/s, SGLang)* | `5,157 tok/s` | **`$0.075`** *(`$0.075`)* | **`33.8–34.2 Wh`** | **Best Team Sweet Spot (`c=16..64` — beats 5090 & PRO 6000!)** |
| **1× RTX 5090 32GB** *(575 W)* | SM120 · 32 GiB | `$0.567/h` *(`$0.467`)* | **`391.3` / `567.5`** *(Strata)* | **`664.7`** (`117.7`/s, Strata) | `1,241.4 tok/s` *(`c=64`, `136.8`/s queued, SGLang)* | `6,894 tok/s` | `$0.127` *(`$0.104`)* | `91.5 Wh` | **Fastest Solo & `c=1..6` Interactive Coding on Earth** |
| **2× RTX 5070 Ti 16GB** *(PCIe Gen3, no P2P)* | SM120 · 32 GiB | `$0.363/h` *(`$0.320`)* | `220.1` / `327.0` *(Strata)* | **`564.4`** (`109.7`/s, Strata `6×131K`) | `564.4 tok/s` *(Strata beats SGLang `493.4`!)* | `3,347 tok/s` | `$0.179` *(`$0.157`)* | `160.4 Wh` | **Best Budget Buy / Rent for `c=1..6` Coding Swarms** |
| **1× RTX 4090 48GB** *(Modded VRAM, 300 W)* | SM89 · 48 GiB | `$0.481/h` *(`$0.401`)* | `276.9` / `375.0` *(Strata)* | `465.6` (`84.6`/s, Strata) | `561.1 tok/s` *(`c=24`, `25.2`/s, Strata)* | `5,132 tok/s` | `$0.238` *(`$0.199`)* | `136.2 Wh` | **Strong Single-Card Ada 48GB Strata Server** |
| **2× RTX 4060 Ti 16GB** *(no P2P, Local Ref)* | SM89 · 32 GiB | `~$0.18/h` *(approx)* | `124.4` / `205.4` *(Strata)* | `292.9–300.4` (`50.1`/s, Strata `6×131K`) | `837.9 tok/s` *(`924.6` pk @ `c=64`, SGLang)* | `2,951 tok/s` | `~$0.060` *(approx @ `c=64`)* | `~61 Wh` *(SGLang)* | **Lowest CapEx Home Rig (`$900` GPUs) · Realism-Bench v2.0 Proven** |
| **1× CMP 170HX 64GB HBM2e** *(GA100 Mining)* | SM80 · 64 GiB | `$0.431/h` *(`$0.373`)* | `169.6–175.0` / `205.5` *(Strata)* | `330.7` (`59.1`/s, Strata) | **`2,669.1 tok/s`** *(`c=64`, `44.1`/s, **SGLang SM80 Pure BF16 KV!**)* | `2,433 tok/s` | **`$0.045`** *(`$0.039` floor!!)* | **`25.5 Wh`** | **#1 Cheapest Vast.ai `$/1M` & Pure BF16 KV Batch King (w/ our SM80 patch!)** |

---

## Key Engineering Findings (What Marketing Slides Don't Tell You)

### 1. Why `RTX PRO 6000 Max-Q 96GB` Destroys `RTX 5090 32GB` by `4.27×` at High Concurrency
- Qwen4-35B-A3B NVFP4 weights occupy **`23.4 GiB`** in VRAM.
- On a **`32 GB` RTX 5090**, only `~5 GiB` remains for Mamba states + FP8 KV cache, capping SGLang to ~10–12 simultaneously running requests (`1,241.4 tok/s`, `$0.127/1M`, `91.5 Wh/1M`).
- On a **`96 GB` RTX PRO 6000 Max-Q**, **`~68 GiB`** remains purely for **`976` Mamba state slots + `3,288,384` FP8 KV tokens**, allowing **all `128` requests to run concurrently inside one NVFP4 Tensor Core batch** at **`5,306.7 tok/s` E2E (`43.1 tok/s` per stream — still well above the 30 tok/s usability floor!)** while drawing only **`276.1 W`** (**`14.5 Wh / 1M` output tokens = `$0.0022` electricity at `$0.15/kWh`**!).

### 2. The Hidden Sweet Spot: `RTX PRO 5000 48GB` Wins `c=16..64`
- At **`$0.609/h`** (half the rental cost of `PRO 6000 96GB`), `RTX PRO 5000 48GB` leaves `~22 GiB` free for **`288` Mamba slots + `977,792` FP8 KV tokens**.
- It saturates compute at just **`c=32`** (`2,245.3 tok/s` E2E, **`75.5 tok/s` per stream × 32**) for **`$0.0753 / 1M`**, beating BOTH `RTX 5090` (`$0.127–$0.141/1M`) AND `RTX PRO 6000` (`$0.127/1M` @ `c=32`, `$0.085/1M` @ `c=64`) across the entire `16–64` concurrent-agent range. `PRO 6000 96GB` only overtakes it when sustained demand reaches `c=64..128+`.

### 3. Strata vs SGLang Crossover Rule (Applies Across Every GPU!)
- **Low Concurrency (`c=1..6` interactive coding / personal agent swarm):** **Strata `v0.2.28`** wins per-stream speed by **`2.0×–3.0×`** on every single GPU thanks to native `Q4_0` MTP speculative decoding (`RTX 5090`: `391–568 tok/s` vs SGLang `189 tok/s`; `PRO 6000`: `340–481 tok/s` vs SGLang `175 tok/s`).
  - **Single-GPU flag rule:** Always set **`STRATA_PIPED_MTP=0`** on 1-GPU rigs (`+16%` faster single-stream); enable `STRATA_PIPED_MTP=1` only on 2-GPU pipeline splits.
- **High Concurrency (`c=16..128` team / API pool):** **SGLang 1.0 Native SM120 NVFP4** pulls massively ahead whenever VRAM >= 32 GB single-GPU (`2×` on 5090, `4.4×` on PRO 5000, `9.6×` on PRO 6000).
- **Important Negative Finding on `2× RTX 5070 Ti 16GB` (PCIe Gen3, No P2P):** **Strata `6×131K` Swarm (`564.4 tok/s`, `$0.179/1M`) beat SGLang `TP=2` NVFP4 (`493.4 tok/s`, `$0.204/1M`) on BOTH solo AND peak batch throughput!** Strata's 2-stage pipeline (`--layer-split 22`) crosses PCIe once per token, whereas `TP=2` pays 80 PCIe AllReduces (`--disable-custom-all-reduce` required!) and gets starved of Mamba slots on `2× 16 GB`.

### 4. Plot Twist of the Lab: Unlocking `CMP 170HX 64GB HBM2e` (and `A100`) to **`2,669 tok/s` (`$0.0448/1M`, Pure BF16 KV!)**
- **Physical silicon facts (`cudaDeviceGetAttribute`):** GA100 `SM80`, `70 SMs` (vs A100's 108), `1,410 MHz` core, `1,525 GB/s` real HBM2e bandwidth (`4096-bit` bus, 4×16 GB stacks = **64 GB hardware ceiling; no 80 GB version exists**), `PCIe Gen2 x16`, **no native FP8 or NVFP4 Tensor Cores**.
- **Stock SGLang crashed on SM80:** Stock SGLang PR #55182 crashed in `qwen4_exp.py` (`_gather_ple_embedding_from_pinned_kernel`) with `type fp8e4nv not supported in this architecture`, leaving SM80 stuck on Strata (`349 tok/s`, `$0.342/1M`).
- **Our 12-line SM80 bit-exact FP8 E4M3FN Triton patch (`patches/sglang-sm89/apply_patches.py`):** Decodes the host-pinned FP8 E4M3FN PLE table bit-exact via `uint8 -> fp32` bit-math inside Triton, unlocking **`SGLang 1.0 Marlin W4A16` + `858,944` Pure Unquantized BF16 KV tokens + `493` Mamba slots (`98` concurrent requests!)** on `1× CMP 170HX 64GB` — verified 100% coherent on code & math!
- **Result (`7.64×` speedup over Strata on the exact same card!):** **`2,669.1 tok/s` E2E @ `c=64` (`44.1 tok/s` per stream × 64, `244.6 W`, `25.5 Wh/1M`) = `$0.0448 / 1M output` (`$0.0388 / 1M` at `$0.373/h` live Vast.ai floor)** — **30% cheaper per million tokens on Vast.ai than `RTX PRO 6000 Max-Q 96GB` (`$0.064/1M` / `$0.052/1M` floor), with zero KV quantization!**
- **Clear split between the two champions:**
  - **`1× CMP 170HX 64GB` + SGLang SM80 patch:** #1 **lowest `$/1M` on Vast.ai (`$0.039–$0.045/1M`)**, Pure BF16 KV, lowest CapEx if bought salvage (`~$1,200`), great `c=32..64` batch farms — but slower `c=1` (`112–175 tok/s`) and slower prefill (`2,146 tok/s`).
  - **`1× RTX PRO 6000 Max-Q 96GB` + SGLang NVFP4:** #1 **single-card density (`5,307 tok/s`, `c=128`)**, **#1 energy efficiency (`14.5 Wh/1M`)**, **`5×` faster prefill (`10,647 tok/s`)**, **`3.8×` larger KV (`3.28M` FP8 KV)**, and **`2×` faster solo coding (`340–481 tok/s`)**.

---

## Per-GPU Detailed Benchmark Receipts

- [`rtx-pro-6000-maxq-96gb/BENCHMARKS.md`](gpus/rtx-pro-6000-maxq-96gb/BENCHMARKS.md) — `5,306.7 tok/s` SGLang NVFP4 (`c=128`, `$0.064/1M`, `14.5 Wh/1M`) + DFlash2 crossover + 5-Domain Specialist Ceiling & Power-Trio (`91.2%` compound)
- [`decision-routers/BENCHMARKS.md`](../decision-routers/BENCHMARKS.md) — 9-Model Commercial Apache-2.0 Decision Model Head-to-Head (`karpo-31B` `98.3%`, `adjudex-4b-v7` `95.0%/96.7%` @ `28.2 ms`, `d3.1-nano` `95.0%` in `4.4 GiB`)
- [`rtx-pro-5000-48gb/BENCHMARKS.md`](gpus/rtx-pro-5000-48gb/BENCHMARKS.md) — `2,245.3 tok/s` SGLang NVFP4 (`c=32`, `$0.075/1M`, `34.2 Wh/1M`) + Strata `w24` + `tqLLM`
- [`rtx-5090-32gb/BENCHMARKS.md`](gpus/rtx-5090-32gb/BENCHMARKS.md) — `567.5 tok/s` JSON / `391.3 tok/s` Code Strata `c=1` + `1,241.4 tok/s` SGLang NVFP4 (`c=64`) + `tqLLM`
- [`rtx-5070-ti-16gb-x2/BENCHMARKS.md`](gpus/rtx-5070-ti-16gb-x2/BENCHMARKS.md) — `564.4 tok/s` Strata `6×131K` Swarm (`$0.179/1M`) vs `493.4 tok/s` SGLang `TP=2` NVFP4
- [`rtx-4090-48gb/BENCHMARKS.md`](gpus/rtx-4090-48gb/BENCHMARKS.md) — `561.1 tok/s` Strata `w24` (`$0.238/1M`) + `347.8 tok/s` `tqLLM` JSON
- [`rtx-4060-ti-16gb-x2/BENCHMARKS.md`](gpus/rtx-4060-ti-16gb-x2/BENCHMARKS.md) — Full 4-engine reference + Realism-Bench v2.0 live PASS receipts ([Recipe Card](gpus/rtx-4060-ti-16gb-x2/RECIPE-CARD.md))
- [`cmp-170hx-64gb/BENCHMARKS.md`](gpus/cmp-170hx-64gb/BENCHMARKS.md) — Strata `6×131K` Pure FP16 KV, `12×131K` (1.57M KV), `24×16K`, `Q8_0` lossless, `tqLLM` Native Vision, `llama.cpp` Vision, and SGLang SM80
