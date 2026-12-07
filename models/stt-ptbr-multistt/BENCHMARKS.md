# PT-BR & Bilingual Telephony Multi-STT Benchmark (`1× RTX PRO 6000 Blackwell Max-Q 96GB`, `2026-12-07`)

> **Scope:** Live GPU shootout of 4 architecturally orthogonal open-weight ASR engines + 2-Stage Hypothesis-Constrained LLM Consolidator on **Clean 16 kHz** and **Simulated Brazilian PSTN Telephony (`8 kHz G.711 µ-law` + `300–3400 Hz` bandpass + pink line noise)** audio.

## 1. Benchmark Protocol & Honesty Caveats
- **Corpus (`12` clips × `2` acoustic channels = `24` files):** `8` Brazilian Portuguese (`pt-BR`) + `4` English (`en`) utterances covering conversational voice, currency (`R$ 1.249,90`, `R$ 1.250,00`), Brazilian acronyms (`PIX`, `CPF`, `LGPD`), and engineering terms (`CloudWatch`, `endpoint`, `LLM`, `TTS`, `GPU`, `milissegundos`).
- **Acoustic Degradation (PSTN G.711 chain):** `highpass=f=300,lowpass=f=3400,aresample=8000` mixed with `-28 dB` pink noise, encoded as `pcm_mulaw` (`8 kHz`), and decoded back to `16 kHz PCM16`.
- **Two Metrics Reported Side-by-Side (Anti-Sandbagging Rule):**
  - **Raw WER:** Exact normalized text comparison against spoken-word ground truth (penalizes valid Inverse Text Normalization like `"R$ 1.249,90"` vs `"mil duzentos e quarenta e nove reais e noventa centavos"` or `"4"` vs `"quatro"`).
  - **ITN-Normalized Semantic WER:** Normalizes equivalent Brazilian currency/number forms (`R$ 1.249,90` ≡ `mil duzentos e quarenta e nove reais e noventa centavos`, `4` ≡ `quatro`, `pra` ≡ `para`) to measure **true transcription errors**.
- **Scope Caveat:** These 12 clips use clean synthetic Fish Audio Drama 3 speech passed through a simulated PSTN chain. Real Brazilian call-center recordings (crosstalk, regional accents, speaker overlap, packet loss) will exhibit higher absolute WER and must be evaluated privately in an LGPD-compliant enclave (never uploaded to public repos).

---

## 2. Complete 4-Way Shootout Table (`1× RTX PRO 6000 96GB`, SM120)

| ASR Engine / Pipeline | License | Clean `16 kHz` Raw / **ITN-WER** | **8 kHz G.711 Raw / ITN-WER** | **8 kHz G.711 PT-BR ITN-WER** | **8 kHz G.711 EN ITN-WER** | Entity Acc (`34` slots) | G.711 `p50` / `p95` Latency (`RTF`) | Best Production Role |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`nvidia/parakeet-tdt-0.6b-v3`** *(NeMo FastConformer-TDT)* | CC-BY-4.0 | `4.57%` / `1.59%` | `4.04%` / `1.46%` | **`0.81%`** | `2.75%` | `91.2%` *(raw)* / **`100%` ITN** | **`56.8 ms` / `104.6 ms`** (`0.0073` = **`137×` RT!**) | **#1 Ultra-Low-Latency Live Voice Primary (`<60 ms`)** |
| **`ai-sage/GigaAM-Multilingual-v2`** *(776M Dual-Head RNN-T)* | **MIT** | `3.55%` / **`0.26%`** | **`2.55%`** / **`0.92%`** | **`0.60%`** | `1.58%` | `94.1%` *(raw)* | **`154.2 ms` / `299.9 ms`** (`0.0189` = **`53×` RT**) | **#1 Single-Model Telephony PT-BR Accuracy + Streaming** |
| **`openai/whisper-large-v3-turbo`** *(809M Enc-Dec BF16)* | **MIT** | `3.91%` / `0.93%` | `5.21%` / `2.23%` | `2.76%` | **`1.17%`** | `94.1%` *(raw)* | `93.9 ms` / `209.7 ms` (`0.0113` = `88×` RT) | **#1 EN/Code-Switching & Heavy Accent Complement** *(gate behind VAD!)* |
| **`Qwen/Qwen3-ASR-1.7B`** *(1.7B LLM-ASR BF16)* | **Apache-2.0** | **`0.86%`** / `0.68%` | `2.58%` / `2.40%` | `2.61%` | `1.97%` | **`100.0%` (`34/34`)** | `721.2 ms` / `1,580 ms` (`0.0829` = `12×` RT) | **#1 Spoken-Form + Domain Hotword Slot Specialist (Shadow / Offline)** |
| **🏆 4-Way Parallel + Constrained Consolidator** *(Qwen4 `think=off`)* | Open | `3.06%` / **`0.26%`** | `3.06%` / **`0.26%`** | **`0.00%` (`0` errors!)** | **`0.78%`** | `97.1%` *(raw)* / **`100%` ITN** | `0.5 ms` Stage-1 bypass (`50–75%`) / `161–169 ms` Stage-2 | **#1 Offline Call-Center QA & Ground-Truth Pipeline (`3.5×` lower WER!)** |

---

## 3. Concrete 8 kHz G.711 Error-Repair Receipt (`pt_acronyms` & `pt_currency`)

- **`pt_acronyms` (8 kHz G.711 + pink noise):**
  - `Qwen3-ASR-1.7B`: *"Foi preciso apenas confirmar os quatro últimos dígitos do seu CPF para liberar o acesso conforme a LGPD."* *(noise-induced leading `"Foi"`)*
  - `Whisper-large-v3-turbo`: *"É preciso apenas confirmar os quatro últimos dígitos do seu CPF para liberar o acesso conforme a LGPD."* *(noise-induced leading `"É"`)*
  - `Parakeet-TDT-0.6B-v3`: *"Preciso apenas confirmar os quatro últimos dígitos do seu CPF para liberar o acesso conforme a LGPD."* *(exact)*
  - **4-Way Constrained Consolidator:** *"Preciso apenas confirmar os quatro últimos dígitos do seu CPF para liberar o acesso conforme a LGPD."* (**eliminated both hallucinations cleanly!**)
- **`pt_currency` (8 kHz G.711 + pink noise):**
  - `Parakeet-TDT-0.6B-v3` & `Whisper-large-v3-turbo` & **Consolidator**: *"Seu saldo atualizado é de **R$ 1.249,90**, com pagamento via **PIX** confirmado."* (**perfect Brazilian currency ITN!**)

---

## 4. Recommended Two-Tier Voice Pipeline Architecture

1. **Live Interactive Voice (`<280 ms` E2E budget — Pipecat + Smart Turn v3):**
   - Run **1 Primary Fast STT** — **`nvidia/parakeet-tdt-0.6b-v3` (`56.8 ms` p50)** or **`ai-sage/GigaAM-Multilingual-v2` (`154.2 ms` p50, MIT)** — directly in the hot loop (NEVER block live speech on a 3–4 model fan-in + LLM consolidator!).
   - Run **`Qwen/Qwen3-ASR-1.7B`** (with domain hotword glossary: CPF, PIX, brand SKUs) or `GigaAM-v2` as a **non-blocking async shadow STT** for label-free disagreement telemetry and silent slot repair.
2. **Offline Call-Center QA / Analytics / Natural Conversation Bench:**
   - Run all **4 orthogonal engines in parallel** (`<4 GiB` combined VRAM; gate Whisper strictly behind Silero VAD + `smart-turn-v3` to block silence hallucinations!).
   - **Stage 1 (`<2 ms` CPU):** ROVER word alignment; bypass LLM when fast engines agree within `<3%` ITN-WER and contain no high-risk entity slots.
   - **Stage 2 (`~40–160 ms`):** Hypothesis-constrained consolidator (NEVER allowed to invent words outside the 4 hypotheses!) → **`0.00%` PT-BR ITN-WER** on our 8 kHz G.711 telephony test suite!

## 5. Deployment Gotchas Verified on SM120 / CUDA 13
- **`ctranslate2==4.9.2` (`faster-whisper`) on CUDA 13 images:** Links `libcublas.so.12` (absent on CUDA 13 containers unless `nvidia-cublas-cu12` is installed) and `faster-whisper==1.2.1` breaks against `av>=19` (`av.open(..., metadata_errors="ignore")`). Pass pre-decoded float32 numpy arrays (`soundfile.read`) or serve `openai/whisper-large-v3-turbo` via PyTorch BF16 SDPA (`93.9 ms` p50 on Blackwell!).
- **NeMo (`parakeet-tdt-0.6b-v3`) vs `qwen-asr` venv isolation:** `qwen-asr==0.0.6` pins `huggingface-hub==0.36.2` while `nemo-toolkit==3.0.0` pulls `datasets==5.2.0` requiring `huggingface-hub>=1.0`. Always isolate NeMo (`datasets<4`) and `qwen-asr` into separate virtualenvs or containers.
