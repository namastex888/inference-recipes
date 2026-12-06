# `crates/arca-roster` — Rust Backend Specification for the Alex Model Roster

> **Target Repo:** `automagik-si/arca` (`edition = "2024"`, `Apache-2.0`, `unsafe_code = "forbid"`, zero unpinned dependencies — reuses workspace `axum`, `reqwest`, `rusqlite`, `serde`, `serde_json`, `sha2`, `ed25519-dalek`, `tokio`).
> **Catalog Source of Truth:** `namastex888/inference-recipes/alex-catalog.json` + `gpu-economics.json`
> **Reference Validator:** `tools/alex-roster/generate_litellm_pricing.py`

---

## 1. Crate Layout

```text
crates/arca-roster/
  Cargo.toml              # Depends only on pinned workspace crates (serde, serde_json, sha2, tokio, reqwest, axum, rusqlite)
  src/
    lib.rs                # Public API + RosterService
    license.rs            # Type-level LicenseGate: VerifiedPublicLicense -> PublicModel vs InternalModel
    catalog.rs            # ModelSpec, WeightDigest([u8; 32]), SpeedSla, ImmutableVersionedId
    pricing.rs            # Pure integer PicoUsd(u64) calculator + 2x Carbon Credits + Brazilian por-dentro tax
    scheduler.rs          # Work-conserving Virtual Token Counter (VTC w/ decay) + strict paid-over-free AIMD yield
    router_auto.rs        # `model: alex` auto-router powered by `alex-decide` + Thesis 1 cache-aware session hysteresis + sidecar primitives
    promotion.rs          # Reversible Seed -> Shadow -> Canary -> Promoted state machine (speed + eval gates)
    consent.rs            # Request admission taint ConsentLane::Commons{notice_version} | Private + PiiManifest
    litellm_sync.rs       # Staged LiteLLM /model/new + /model/info sync with read-back verification (fail closed)
    sgl_bridge.rs         # Live worker digest attestation + /add_worker & /remove_worker bridge
  tests/
    invariants.rs         # Property tests: zero-waste VTC fairness, license non-leakage, immutable embeds, pico-USD determinism
```

---

## 2. Core Type-Level Invariants (Unrepresentable Invalid States)

### Invariant 1 — License Gate by Rust Type & Weight SHA-256 Digest (`license.rs`)
```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifiedPublicLicense {
    Apache2,
    Mit,
    Bsd3Clause,
    CcBy4,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct WeightDigest([u8; 32]);

/// Constructible ONLY from an allowlisted license bound to a verified weight digest.
/// LiteLLM public sync and public billing accept ONLY `&PublicModel`.
/// Fish Audio (`fish-audio-research-license`) and unverified drafts (`alex-dflash2`)
/// can ONLY construct `InternalModel`, making accidental public exposure a compile error.
pub struct PublicModel {
    id: ModelId,
    digest: WeightDigest,
    license: VerifiedPublicLicense,
    speed_sla: SpeedSla,
    stage: ProvenanceStage,
}

pub enum RosterEntry {
    Public(PublicModel),
    Internal(InternalModel),
}
```

### Invariant 2 — Pure Integer Money + Carbon-Negative Economics (`pricing.rs`)
```rust
/// 1 USD = 1_000_000_000_000 PicoUsd. Converted to f64 ONLY at the LiteLLM JSON boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct PicoUsd(pub u64);

pub struct EconomicsPolicy {
    pub target_utilization_bps: u16,      // 5000 = 50%
    pub fair_margin_bps: u16,             // 1500 = 15% (10% reserve + 5% Commons/free energy)
    pub tax_rate_bps: u16,                // Brazilian por-dentro gross-up: gross = net / (1 - tax)
    pub pue_bps: u16,                     // 11500 = 1.15x
    pub grid_gco2e_per_kwh: u32,          // 400 global conservative, 90 BR
    pub carbon_multiplier_bps: u16,       // 20000 = 2.0x carbon-negative
    pub carbon_usd_per_tonne_cents: u64,  // 15000 = $150.00/tonne verified permanent removal
}
```
- `sync_litellm` stages a generation (`price_version = sha256(catalog || econ || tax || grid)`), reads back `/model/info` to verify exact equality, and flips atomically. Any mismatch fails closed.
- Every usage row in `LiteLLM_SpendLogs` / `cloud.sqlite` stamps `price_version`, `wh_per_1m`, `gco2e_per_1m`, and `carbon_pico_usd`.

### Invariant 3 — Derived Provenance & Mandatory Speed Gate (`promotion.rs`)
```rust
pub struct SpeedSla {
    pub min_per_stream_tps: f32,
    pub max_ttft_p95_ms: u32,
}

pub struct EvalReceipt {
    pub eval_set_sha256: [u8; 32],
    pub intelligence_score: f64,
    pub measured_per_stream_tps: f32,
    pub measured_ttft_p95_ms: u32,
    pub measured_wh_per_1m: f64,
    pub measured_usd_per_1m: f64,
    pub signature_ed25519: [u8; 64],
}

/// Specialist stage CANNOT be constructed unless:
/// 1. Worker digest != baseline Qwen4 digest,
/// 2. EvalReceipt beats baseline Intelligence Score, AND
/// 3. EvalReceipt strictly satisfies `speed_sla` (no slow model can ever promote!).
pub enum ProvenanceStage {
    LiveVerified { digest: WeightDigest },
    CatalogSeed { baseline_digest: WeightDigest, review_deadline_unix: i64 },
    SpecialistVerified { digest: WeightDigest, receipt: EvalReceipt },
}
```
- **Immutable Embeddings:** `EmbeddingModelId` validates suffix `-v<N>` at construction and rejects any digest change on an existing version (must publish `-v<N+1>`).

### Invariant 4 — Work-Conserving Zero-Waste `alex-free` Scheduler (`scheduler.rs`)
- **Zero static throttling when idle:** `free_budget = total_slots.saturating_sub(paid_inflight + safety_reserve)`. Solo free user receives 100% of `free_budget`.
- **Virtual Token Counter (VTC) with exponential decay (`half_life = 20m`):** Reserve `prompt_tokens + max_tokens` at dispatch, true up on completion; always dispatch the backlogged Sybil bucket (`verified_account -> /24 or /48 -> ASN`) with the lowest decayed token count (`per_bucket_cap = max(1, free_budget / active_buckets)`).
- **AIMD Paid TTFT Guard:** On paid `p95 TTFT` breach, shrink `free_budget` multiplicatively, halt new free admissions first, then shed only the youngest in-flight free stream with `503 Service Unavailable` + `Retry-After`.
- **Required Property Tests:**
  1. Never dispatch free while paid is queued.
  2. Never leave a slot idle while free is backlogged and `free_budget > 0`.
  3. Bounded unfairness between any two continuously backlogged free buckets.

### Invariant 5 — Consent Taint Fixed at Admission (`consent.rs`)
```rust
pub enum ConsentLane {
    Commons { notice_version: String },
    Private,
}

/// The Commons dataset writer accepts ONLY `CleanedCommonsRecord`, which can ONLY be
/// constructed from `ConsentLane::Commons` + an already-written `PiiManifest`
/// (Brazilian CPF/CNPJ/PIX/CEP deterministic validators + NER + alex-guard).
/// Private Arca pod traffic and `health`/`legal` LGPD domains are excluded by type.
pub struct CleanedCommonsRecord { /* private fields */ }
```

### Invariant 6 — Cache-Aware Auto-Routing (`router_auto.rs` — Solving Thesis 1)
When a user calls **`model: "alex"`**, `router_auto.rs` calls **`alex-decide`** (`hindsight-ai/hs-decide-1-flash`, Apache-2.0, `0.8B`, single forward pass `< 15 ms`, zero generated tokens) **without destroying multi-turn prefix caches**:
1. **Cold Turn 1 (`ctx_tokens <= sticky_threshold_tokens`, default `4096`):** `alex-decide` classifies `{modality, domain, urgency, LGPD sensitivity}` and selects the optimal downstream tier (`alex-eco`, `alex-cx`, `alex-code`, `alex-vision`, `alex-voice`, etc.), **pinning the session** (`session_id -> pinned_model + worker_id`).
2. **Warm Turn N (`ctx_tokens > sticky_threshold_tokens`):** Stay **100% sticky** on the pinned warm KV prefix (`93-96%` cache hit!) UNLESS `expected_gain > prefill_recompute_cost(ctx_tokens) + energy_penalty_wh`.
3. **Zero-Invalidation Sidecar Primitives (Understanding the Past Lane):** Tiny sub-25ms CPU/micro-GPU specialists run *outside* the main LLM KV prefix and enrich the prompt without invalidating prefix caches:
   - `alex-date` (`hindsight-ai/hs-date-1`, MIT, `4.8M`, `~1 ms` CPU) resolves temporal filters (`"last week"`, `"semana passada"`).
   - `alex-ocr-triage` (`davanstrien/ocr-decision-0.8b`, Apache-2.0, `~20 ms`) skips heavy `alex-ocr` on pages with clean text layers.
   - `alex-rerank` (`hindsight-ai/hs-rerank-1`, MIT, `15M` active transformer) + `alex-embed-v1` / `alex-embed-omni-v1` retrieve past context cleanly.
   - `alex-memory-guard` (`yuu1ch13/momonga-memory-guard-small`, Apache-2.0) vets every proposed episodic memory before persistence.
   - `alex-turn` (`pipecat-ai/smart-turn-v3`, BSD-2-Clause, `12 ms` CPU) detects acoustic turn completion in Pipecat voice pipelines.
4. **Honest Benchmarking:** Every `model: "alex"` request logs `{chosen_model, decision_confidence, session_pinned_hit, estimated_prefill_tokens_saved, estimated_wh_saved}` so Alexandria benchmarks auto-routed sessions directly against single-model baselines on Wh, $, TTFT, and Intelligence Score.

---

## 3. Rollout Slices in `arca`
1. **R1 (Pure library crate, zero live risk):** Add `crates/arca-roster` to workspace `Cargo.toml` implementing `license`, `catalog`, `pricing` (bit-exact parity with `generate_litellm_pricing.py`), `consent`, `scheduler`, and `router_auto` with full unit & property tests (`cargo test -p arca-roster`).
2. **R2 (Wire into `llm-router-dedicated` & LiteLLM sync):** Mount `scheduler` + `router_auto` (`model: alex`) in front of `sgl-router` for zero-waste `alex-free` + `X-Alex-*` derived provenance headers, and run `litellm_sync` against `https://llm.automagik.si` so every `alex-*` model has live `cost + fair margin + 2x carbon + tax` metering.
3. **R3 (Small Specialist & Understanding-the-Past Workers):** Deploy `alex-decide` (`hs-decide-1-flash`), `alex-date` (`hs-date-1` CPU), `alex-memory-guard` (`momonga-memory-guard-small`), `alex-ocr-triage` (`ocr-decision-0.8b`), `alex-turn` (`smart-turn-v3`), `alex-embed-v1` (`Qwen3-Embedding-0.6B`), `alex-embed-omni-v1` (`google/embeddinggemma-2`), `alex-rerank` (`hs-rerank-1` + `Qwen3-Reranker-0.6B`), `alex-ocr` (`ibm-granite/granite-docling-v2-2b`), `alex-stt` (`ai-sage/GigaAM-Multilingual-v2`), `alex-guard` (`Qwen/Qwen3Guard-Gen-0.6B`), plus internal-only `alex-tts-pt` / `alex-tts-en` (`fishaudio/drama-3` gated as `InternalModel`).
