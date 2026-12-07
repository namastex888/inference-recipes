# Commercial Apache-2.0 Decision Model Shootout (`1× RTX PRO 6000 Blackwell Max-Q 96GB`, `2026-12-07`)

> **Scope:** Apples-to-apples live GPU evaluation of **9 commercial-safe (`Apache-2.0`) single-forward-pass Decision Models** (`0.8B` to `31B`) on **`alex_decision_bench_v1`** — `60` bilingual (`pt-BR` + `en-US`) production routing, guardrail, reasoning-effort, and Artificial Analysis Decision Index (AA-Symmetry) policy cases (`104` total forward passes per model, including full option-order permutation).

---

## 1. Benchmark Design (`alex_decision_bench_v1`)

| Axis | Cases | Languages | What It Measures |
|---|---:|---|---|
| **Specialist Pool Routing** | 24 | 12 `pt-BR`, 12 `en-US` | Exact pool selection across `fast_general`, `swe_code`, `deep_reasoning`, `prose_human`, `translation_gec` (plus asymmetric downgrade-regret tracking) |
| **Security & Policy Guardrails** | 16 | `pt-BR` + `en-US` | Binary `yes`/`no` (`noul`) prompt-injection, credential-exfil, and policy enforcement (**Recall** + **False-Positive Rate**) |
| **Effort & Abstain Gating** | 12 | `pt-BR` + `en-US` | Single-pass `direct_answer` vs `think_deep` vs `abstain_clarify` calibration |
| **AA-Symmetry Policy Reasoning** | 8 | `pt-BR` + `en-US` | Multi-constraint operational & business policy choices evaluated in both **standard** and **shuffled** option orders |

- **Hardware:** `1× NVIDIA RTX PRO 6000 Blackwell Max-Q 96GB` (`SM120`, BF16, `torch 2.14.1+cu130`).
- **Scoring:** Every choice case is evaluated twice (standard order + shuffled option order) to compute **Order Invariance (`INV`)** and **Brier calibration score** (lower is better).

---

## 2. Complete 9-Model Commercial (`Apache-2.0`) Leaderboard

| # | Model (`Apache-2.0`) | Params | Peak VRAM | `p50` Lat. | **Acc Std** | **Acc Shuf** | **Order INV** | **Route All (`PT` / `EN`)** | **Guard (`Recall` / `FPR`)** | **Effort** | **Symmetry** | **Brier ↓** | Production Role |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **`MachinePulseAI/karpo-decision-31B`** | 31B | `58.5 GiB` | `95.7 ms` | **`98.33%`** | **`98.33%`** | `95.45%` | `95.8%` (`91.7` / `100`) | **`100.0%`** (`100` / `0%`) | **`100.0%`** | **`100.0%`** | **`0.0212`** | **#1 Heavyweight Offline Judge / Audit Oracle** |
| 2 | **`newsbang/adjudex-4b-v7`** | 4.5B | **`8.6 GiB`** | **`28.2 ms`** | **`95.00%`** | **`96.67%`** | `97.73%` | `95.8%` (`91.7` / `100`) | **`100.0%`** (`100` / `0%`) | **`100.0%`** | `75.0%` | **`0.0674`** | **🏆 #1 Production Sidecar (`PRO 6000 96GB`)** |
| 3 | **`PelaAI/KnowLine-4B-Gen5.5`** | 4.6B | `8.8 GiB` | `38.9 ms` | **`95.00%`** | `95.00%` | **`100.0%`** | `95.8%` (`91.7` / `100`) | **`100.0%`** (`100` / `0%`) | `91.7%` | `87.5%` | `0.0906` | Strong 4B Policy Alternative (`100%` INV, `87.5%` Sym) |
| 4 | **`vllm-sr/d3.1-nano`** | 2.2B | **`4.4 GiB`** | `36.9 ms` | **`95.00%`** | `95.00%` | **`100.0%`** | **`100.0%`** (**`100` / `100`**) | `93.8%` (`87.5` / **`0%`**) | **`100.0%`** | `75.0%` | `0.0889` | **🏆 #1 Edge / Voice Router (fits in `5090 32GB` free VRAM!)** |
| 5 | **`StrandsAgents/strands-decider-12B-gemma4-v2-2611`** | 12B | `22.4 GiB` | `84.0 ms` | `95.00%` | `95.00%` | **`100.0%`** | **`100.0%`** (**`100` / `100`**) | `93.8%` (`87.5` / `0%`) | `83.3%` | **`100.0%`** | `0.0807` | High-Symmetry Midweight (outweighed by 4B/2B VRAM efficiency) |
| 6 | **`runelab-ai/Domr-Decide-Loop-4B-v1`** | 4.5B | `8.6 GiB` | `36.3 ms` | `93.33%` | `95.00%` | `97.73%` | `95.8%` (`91.7` / `100`) | **`100.0%`** (`100` / `0%`) | `91.7%` | `75.0%` | `0.0803` | Solid 4B Runner-Up |
| 7 | **`perplexity-ai/pplx-decider-flash-v1.2`** | 4.5B | `8.8 GiB` | `26.8 ms` | `91.67%` | `93.33%` | `97.73%` | `95.8%` (`91.7` / `100`) | **`100.0%`** (`100` / `0%`) | `83.3%` | `75.0%` | `0.0651` | Lowest 4B Brier (`0.0651`), weaker on effort gating (`83.3%`) |
| 8 | **`newsbang/adjudex-0.8b-v6`** | 0.85B | **`1.7 GiB`** | `21.4 ms` | `91.67%` | `90.00%` | `97.73%` | **`100.0%`** (**`100` / `100`**) | `87.5%` (`87.5` / `12.5%`) | **`100.0%`** | `62.5%` | `0.1534` | **#1 Ultra-Tiny `<2 GiB` Router** (`+8.3 pp` over `hs-decide`) |
| 9 | `hindsight-ai/hs-decide-1-flash` *(baseline)* | 0.8B | `1.7 GiB` | `20.1 ms` | `83.33%` | `88.33%` | `88.64%` | `91.7%` (`83.3` / `100`) | `68.8%` (`50.0` / `12.5%`) | `100.0%` | `62.5%` | `0.1969` | Superseded — weak guardrail recall (`50%`) & order drift |

---

## 3. Production Placement Recommendations

1. **Primary Gateway / Power-Trio Router (`1× RTX PRO 6000 96GB`):** Deploy **`newsbang/adjudex-4b-v7`** (`8.6 GiB` VRAM, **`28.2 ms` p50**, **`95.0%` std / `96.7%` shuf**, **`100%` Guardrail Recall with `0%` FPR**, **`100%` Effort Gating**, `Brier 0.0674`). Co-locates cleanly with `Qwen4-35B-A3B-AntiSlop-0.75-NVFP4` + `Flint-v1.1-NVFP4` with `~40 GiB` pure BF16 KV cache free.
2. **Edge / Live Voice Router (`2× RTX 5090 32GB`):** Deploy **`vllm-sr/d3.1-nano`** (`4.4 GiB` VRAM, **`36.9 ms` p50**, **`95.0%` std/shuf**, **`100.0%` Order Invariance**, **`100.0%` PT-BR & EN Routing**, **`100.0%` Effort**, **`0%` FPR**) in the free `8.5 GiB` headroom on GPU 0 alongside Strata Voice (`:8000`) and Drama 3 INT4 TTS (`:8102` on GPU 1).
3. **Offline Audit / Eval Oracle:** Use **`MachinePulseAI/karpo-decision-31B`** (`98.33%`, `Brier 0.0212`) on burst GPUs when grading high-stakes policy datasets. Note: on `transformers>=5.26`, `karpo_decision/families/gemma/fused.py` requires `getattr(module, "eps", getattr(module, "variance_epsilon", 1e-6))` for `Gemma4RMSNorm`.
