#!/usr/bin/env python3
"""Deterministic Fair-Economics + Verified Carbon Credits Pricing Generator for Alex / LiteLLM.

Mirrors the exact integer pico-USD invariants of Arca's `crates/arca-roster`:
1. License allowlist gate: refuses to emit any non-allowlisted or internal-only model
   (e.g., Fish Audio non-commercial weights or unverified-license drafts) to public LiteLLM config.
2. Pure integer money: computes `pico_usd_per_token` (1 USD = 1e12 pico-USD) from measured
   `gpu-economics.json` receipts + `alex-catalog.json` policy, converting to float only at edge.
3. Carbon-negative accounting: adds 2x high-integrity verified carbon removal cost from
   measured Wh/1M x PUE x grid gCO2e/kWh (zero crypto carbon tokens).
4. Brazilian "por dentro" tax gross-up: `gross = net / (1 - tax_rate)`.
5. Speed SLA & immutable embedding version checks enforced on every entry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PICO_PER_USD = 10**12
PICO_PER_1M_TO_USD_PER_1M = 1e-6  # (pico_per_token * 1e6) / 1e12 = pico_per_token * 1e-6
IMMUTABLE_VERSION_RE = re.compile(r"-v[0-9]+$")


class RosterInvariantError(ValueError):
    """Raised when a catalog entry violates a compile/runtime roster invariant."""


@dataclass(frozen=True)
class TokenPricing:
    model_id: str
    stage: str
    base_model: str
    license: str
    billing_mode: str
    wh_per_1m_out: float
    gco2e_per_1m_out: float
    carbon_usd_per_1m_out: float
    raw_out_usd_per_1m: float
    input_pico_usd_per_token: int
    cache_read_pico_usd_per_token: int
    output_pico_usd_per_token: int
    dedicated_gpu_sec_pico_usd: int | None
    price_version: str

    @property
    def input_usd_per_1m(self) -> float:
        return self.input_pico_usd_per_token * PICO_PER_1M_TO_USD_PER_1M

    @property
    def cache_read_usd_per_1m(self) -> float:
        return self.cache_read_pico_usd_per_token * PICO_PER_1M_TO_USD_PER_1M

    @property
    def output_usd_per_1m(self) -> float:
        return self.output_pico_usd_per_token * PICO_PER_1M_TO_USD_PER_1M


def usd_per_1m_to_pico_per_token(usd_per_1m: float) -> int:
    if usd_per_1m < 0 or not math.isfinite(usd_per_1m):
        raise RosterInvariantError(f"Invalid usd_per_1m: {usd_per_1m}")
    # 1M tokens -> per token = usd_per_1m / 1e6; * 1e12 pico/USD = usd_per_1m * 1e6
    return int(round(usd_per_1m * 1_000_000.0))


def compute_carbon_metrics(
    wh_per_1m: float,
    carbon_cfg: dict[str, Any],
    grid_region: str = "GLOBAL_CONSERVATIVE",
) -> tuple[float, float]:
    """Return (gco2e_per_1m, carbon_usd_per_1m) for measured GPU Wh/1M tokens."""
    pue = float(carbon_cfg["pue_overhead"])
    regional = carbon_cfg.get("regional_grid_gco2e_per_kwh", {})
    gco2e_per_kwh = float(
        regional.get(grid_region, carbon_cfg["default_grid_gco2e_per_kwh"])
    )
    mult = float(carbon_cfg["retirement_multiplier"])
    usd_per_tonne = float(carbon_cfg["verified_removal_usd_per_tonne_co2e"])

    kwh_per_1m = (wh_per_1m * pue) / 1000.0
    gco2e_per_1m = kwh_per_1m * gco2e_per_kwh
    tonnes_per_1m = gco2e_per_1m / 1_000_000.0
    carbon_usd_per_1m = tonnes_per_1m * mult * usd_per_tonne
    return gco2e_per_1m, carbon_usd_per_1m


def apply_fair_economics(
    raw_usd_per_1m: float,
    carbon_usd_per_1m: float,
    target_util: float,
    fair_margin: float,
    tax_rate: float,
) -> float:
    """Compute gross USD/1M = ((raw / target_util) * (1 + margin) + carbon) / (1 - tax_rate)."""
    if not (0.0 < target_util <= 1.0):
        raise RosterInvariantError(f"target_utilization out of bounds: {target_util}")
    if not (0.0 <= fair_margin < 1.0):
        raise RosterInvariantError(f"fair_margin out of bounds: {fair_margin}")
    if not (0.0 <= tax_rate < 0.90):
        raise RosterInvariantError(f"tax_rate out of bounds: {tax_rate}")
    # Carbon credits are pass-through (zero margin added on environmental retirement!)
    net_usd_per_1m = (raw_usd_per_1m / target_util) * (1.0 + fair_margin) + carbon_usd_per_1m
    gross_usd_per_1m = net_usd_per_1m / (1.0 - tax_rate)
    return gross_usd_per_1m


def validate_catalog(catalog: dict[str, Any]) -> None:
    """Enforce hard roster invariants before any pricing or LiteLLM config is generated."""
    allowlist = {lic.lower() for lic in catalog["license_policy"]["public_billing_allowlist"]}
    seen_ids: set[str] = set()

    for entry in catalog["public_roster"]:
        mid = entry["model_id"]
        if mid in seen_ids:
            raise RosterInvariantError(f"Duplicate model_id: {mid}")
        seen_ids.add(mid)

        if not entry.get("sellable", False):
            raise RosterInvariantError(f"Public roster entry {mid} must have sellable=true")

        lic = str(entry.get("weights", {}).get("license", "")).lower()
        if lic not in allowlist:
            raise RosterInvariantError(
                f"LICENSE GATE VIOLATION: {mid} has license '{lic}' not in public allowlist {sorted(allowlist)}"
            )

        if entry.get("immutable_version", False) and not IMMUTABLE_VERSION_RE.search(mid):
            raise RosterInvariantError(
                f"IMMUTABILITY VIOLATION: {mid} is marked immutable_version=true and must end in -v<N>"
            )

        if "speed_sla" not in entry or not entry["speed_sla"]:
            raise RosterInvariantError(f"SPEED GATE VIOLATION: {mid} missing speed_sla")

    carbon_cfg = catalog["economics"]["carbon_credits"]
    if not carbon_cfg.get("first_public_retirement_receipt_url"):
        if carbon_cfg.get("status") != "proposal_until_first_public_receipt":
            raise RosterInvariantError(
                "CHARTER HONESTY VIOLATION: carbon_credits must stay labelled 'proposal_until_first_public_receipt' until first_public_retirement_receipt_url is published"
            )
        if carbon_cfg.get("enabled", False):
            raise RosterInvariantError(
                "CHARTER HONESTY VIOLATION: carbon_credits.enabled must remain false until first_public_retirement_receipt_url is published"
            )

    for entry in catalog.get("internal_only_roster", []):
        mid = entry["model_id"]
        if mid in seen_ids:
            raise RosterInvariantError(f"Duplicate model_id across public/internal: {mid}")
        seen_ids.add(mid)
        if entry.get("sellable", False) or entry.get("public_api_enabled", False):
            raise RosterInvariantError(
                f"INTERNAL GATE VIOLATION: {mid} in internal_only_roster cannot be sellable or public"
            )


def compute_price_version(
    catalog: dict[str, Any], econ: dict[str, Any], tax_rate: float, grid_region: str
) -> str:
    h = hashlib.sha256()
    h.update(json.dumps(catalog, sort_keys=True).encode())
    h.update(json.dumps(econ, sort_keys=True).encode())
    h.update(f"tax={tax_rate:.6f};grid={grid_region}".encode())
    return f"alex-price-{catalog['updated_at']}-{h.hexdigest()[:10]}"


def compute_roster_pricing(
    catalog: dict[str, Any],
    econ: dict[str, Any],
    tax_rate: float | None = None,
    grid_region: str = "GLOBAL_CONSERVATIVE",
) -> list[TokenPricing]:
    validate_catalog(catalog)

    ecfg = catalog["economics"]
    target_util = float(ecfg["target_utilization"])
    fair_margin = float(ecfg["fair_margin_rate"])
    cache_ratio = float(ecfg["cache_read_input_discount_ratio"])
    carbon_cfg = ecfg["carbon_credits"]
    effective_tax = float(ecfg["tax_policy"]["default_tax_rate"]) if tax_rate is None else float(tax_rate)

    gpus = econ["gpus"]
    recipes = {e["recipe_id"]: e for e in econ["entries"]}
    price_version = compute_price_version(catalog, econ, effective_tax, grid_region)

    results: list[TokenPricing] = []
    for entry in catalog["public_roster"]:
        mid = entry["model_id"]
        eref = entry["economics_ref"]
        mode = eref["billing_mode"]
        weights = entry["weights"]

        dedicated_gpu_sec_pico: int | None = None

        if "recipe_id" in eref:
            rec = recipes[eref["recipe_id"]]
            gpu = gpus[rec["gpu"]]
            dph = float(gpu["rent_usd_per_hr"])
            conc = str(eref["operating_concurrency"])
            out_tps = float(rec["measured"]["decode_tps"][conc])
            pre_tps = float(rec["measured"]["prefill_tps"])
            watts = float(
                rec["measured"]["wall_watts"]["solo"]
                if conc == "1"
                else rec["measured"]["wall_watts"]["saturated"]
            )
            mtok_out_hr = out_tps * 3600.0 / 1_000_000.0
            mtok_in_hr = pre_tps * 3600.0 / 1_000_000.0

            raw_out = dph / mtok_out_hr
            raw_in = dph / mtok_in_hr
            wh_out = watts / mtok_out_hr
            wh_in = watts / mtok_in_hr
            gco2e_out, carbon_out = compute_carbon_metrics(wh_out, carbon_cfg, grid_region)
            _, carbon_in = compute_carbon_metrics(wh_in, carbon_cfg, grid_region)

            if mode == "free_sponsored_zero_waste":
                in_pico = 0
                cache_pico = 0
                out_pico = 0
            else:
                gross_out = apply_fair_economics(raw_out, carbon_out, target_util, fair_margin, effective_tax)
                gross_in = apply_fair_economics(raw_in, carbon_in, target_util, fair_margin, effective_tax)
                gross_cache = gross_in * cache_ratio
                in_pico = usd_per_1m_to_pico_per_token(gross_in)
                cache_pico = usd_per_1m_to_pico_per_token(gross_cache)
                out_pico = usd_per_1m_to_pico_per_token(gross_out)

                if mode == "dedicated_token_or_gpu_second":
                    # Dedicated 1:1 GPU-second price (cost * (1+margin) + carbon) / (1-tax)
                    gpu_wh_per_sec = watts / 3600.0
                    _, gpu_carbon_per_hr = compute_carbon_metrics(watts, carbon_cfg, grid_region)
                    # Note: compute_carbon_metrics expects Wh per unit; watts = Wh per hour!
                    net_hr = dph * (1.0 + fair_margin) + gpu_carbon_per_hr
                    gross_sec = (net_hr / (1.0 - effective_tax)) / 3600.0
                    dedicated_gpu_sec_pico = int(round(gross_sec * PICO_PER_USD))
                    _ = gpu_wh_per_sec
        elif "est_mtok_per_hr" in eref:
            dph = float(eref["est_gpu_usd_per_hr"])
            mtok_hr = float(eref["est_mtok_per_hr"])
            watts = float(eref["est_watts"])
            raw_out = dph / mtok_hr
            wh_out = watts / mtok_hr
            gco2e_out, carbon_out = compute_carbon_metrics(wh_out, carbon_cfg, grid_region)
            gross = apply_fair_economics(raw_out, carbon_out, target_util, fair_margin, effective_tax)
            in_pico = usd_per_1m_to_pico_per_token(gross)
            cache_pico = int(round(in_pico * cache_ratio))
            out_pico = in_pico if entry["modality"] in ("document_ocr",) else 0
        else:
            # Per-audio-second STT (e.g. GigaAM-Multilingual-v2)
            dph = float(eref["est_gpu_usd_per_hr"])
            audio_hrs = float(eref["est_audio_hours_per_gpu_hr"])
            watts = float(eref["est_watts"])
            raw_per_audio_hr = dph / audio_hrs
            wh_per_audio_hr = watts / audio_hrs
            gco2e_out, carbon_out = compute_carbon_metrics(wh_per_audio_hr, carbon_cfg, grid_region)
            gross_hr = apply_fair_economics(raw_per_audio_hr, carbon_out, target_util, fair_margin, effective_tax)
            # Represent USD per audio-hour as raw_out for table visibility; token fields 0
            raw_out = raw_per_audio_hr
            wh_out = wh_per_audio_hr
            in_pico = 0
            cache_pico = 0
            out_pico = usd_per_1m_to_pico_per_token(gross_hr)  # stored per-hour in metadata below

        results.append(
            TokenPricing(
                model_id=mid,
                stage=entry["stage"],
                base_model=weights["repo"],
                license=weights["license"],
                billing_mode=mode,
                wh_per_1m_out=wh_out,
                gco2e_per_1m_out=gco2e_out,
                carbon_usd_per_1m_out=carbon_out,
                raw_out_usd_per_1m=raw_out,
                input_pico_usd_per_token=in_pico,
                cache_read_pico_usd_per_token=cache_pico,
                output_pico_usd_per_token=out_pico,
                dedicated_gpu_sec_pico_usd=dedicated_gpu_sec_pico,
                price_version=price_version,
            )
        )

    return results


def build_litellm_model_list(
    catalog: dict[str, Any],
    pricing: list[TokenPricing],
    router_endpoints: dict[str, str],
) -> list[dict[str, Any]]:
    """Build LiteLLM model_list entries ONLY for live_verified & catalog_seed LLM roles.

    Internal-only models (e.g., Fish Audio NC weights, unverified drafts) are NEVER emitted.
    """
    by_id = {p.model_id: p for p in pricing}
    model_list: list[dict[str, Any]] = []

    for entry in catalog["public_roster"]:
        mid = entry["model_id"]
        if entry["class"] not in ("auto_orchestrated", "llm_tier", "llm_specialist_seed"):
            continue
        p = by_id[mid]
        pool = entry["router_pool"]
        api_base = router_endpoints.get(pool, router_endpoints["alex-eco"])
        upstream_model = (
            "openai/tqllm"
            if mid == "alex-vision"
            else f"openai/{entry['weights']['repo']}"
        )

        litellm_params: dict[str, Any] = {
            "model": upstream_model,
            "api_base": api_base,
            "api_key": "dummy",
            "timeout": 600,
            "input_cost_per_token": p.input_pico_usd_per_token / PICO_PER_USD,
            "cache_read_input_token_cost": p.cache_read_pico_usd_per_token / PICO_PER_USD,
            "output_cost_per_token": p.output_pico_usd_per_token / PICO_PER_USD,
        }
        if "gateway_enforced_defaults" in entry:
            g = entry["gateway_enforced_defaults"]
            litellm_params["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": bool(g.get("enable_thinking", False))}
            }

        model_info: dict[str, Any] = {
            "input_cost_per_token": p.input_pico_usd_per_token / PICO_PER_USD,
            "cache_read_input_token_cost": p.cache_read_pico_usd_per_token / PICO_PER_USD,
            "output_cost_per_token": p.output_pico_usd_per_token / PICO_PER_USD,
            "max_input_tokens": entry["limits"]["max_input_tokens"],
            "max_output_tokens": entry["limits"]["max_output_tokens"],
            "alex_price_version": p.price_version,
            "alex_stage": entry["stage"],
            "alex_base_model": entry["weights"]["repo"],
            "alex_license": entry["weights"]["license"],
            "alex_wh_per_1m_out": round(p.wh_per_1m_out, 2),
            "alex_gco2e_per_1m_out": round(p.gco2e_per_1m_out, 2),
            "alex_carbon_retirement_multiplier": catalog["economics"]["carbon_credits"]["retirement_multiplier"],
        }

        model_list.append(
            {
                "model_name": mid,
                "litellm_params": litellm_params,
                "model_info": model_info,
            }
        )
        for legacy in entry.get("legacy_aliases", []):
            model_list.append(
                {
                    "model_name": legacy,
                    "litellm_params": dict(litellm_params),
                    "model_info": dict(model_info, alex_legacy_alias_for=mid),
                }
            )

    return model_list


def format_table(pricing: list[TokenPricing], tax_rate: float, grid_region: str) -> str:
    lines = [
        f"Alex Fair-Economics + 2x Carbon Removal Pricing (tax={tax_rate*100:.1f}% por dentro, grid={grid_region})",
        f"Price Version: {pricing[0].price_version if pricing else 'none'}",
        "",
        f"{'Model ID':20s} | {'Stage':17s} | {'Wh/1M':7s} | {'gCO2e/1M':8s} | {'2xCarb$':8s} | {'In $/1M':9s} | {'Cache$/1M':9s} | {'Out $/1M':9s} | {'Dedicated':10s}",
        "-" * 118,
    ]
    for p in pricing:
        ded = (
            f"${(p.dedicated_gpu_sec_pico_usd / PICO_PER_USD) * 3600:.3f}/h"
            if p.dedicated_gpu_sec_pico_usd is not None
            else "-"
        )
        if p.billing_mode == "per_audio_second_estimated":
            lines.append(
                f"{p.model_id:20s} | {p.stage:17s} | {p.wh_per_1m_out:6.2f}* | {p.gco2e_per_1m_out:7.2f}* | ${p.carbon_usd_per_1m_out:6.4f}* | {'(per-hr)':>9s} | {'-':>9s} | ${p.output_usd_per_1m:7.4f}/h | {ded:10s}"
            )
        else:
            lines.append(
                f"{p.model_id:20s} | {p.stage:17s} | {p.wh_per_1m_out:7.2f} | {p.gco2e_per_1m_out:8.2f} | ${p.carbon_usd_per_1m_out:7.5f} | ${p.input_usd_per_1m:8.4f} | ${p.cache_read_usd_per_1m:8.4f} | ${p.output_usd_per_1m:8.4f} | {ded:10s}"
            )
    lines.append("* alex-stt row shows Wh / gCO2e / carbon USD / gross USD per audio-hour.")
    return "\n".join(lines)


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog", type=Path, default=repo_root / "alex-catalog.json")
    ap.add_argument("--economics", type=Path, default=repo_root / "gpu-economics.json")
    ap.add_argument("--tax-rate", type=float, default=None, help="Override Brazilian por-dentro tax rate (0.0-0.89)")
    ap.add_argument("--grid-region", default="GLOBAL_CONSERVATIVE", help="Grid carbon intensity region (GLOBAL_CONSERVATIVE, US, BR, DE, FR, GB, NO)")
    ap.add_argument("--format", choices=["table", "litellm", "open-json"], default="table")
    ap.add_argument("--eco-endpoint", default="http://llm-router-qwen4:4100/v1")
    ap.add_argument("--vision-endpoint", default="http://llm-router-vision:4101/v1")
    ap.add_argument("--dedicated-endpoint", default="http://llm-router-dedicated:4102/v1")
    args = ap.parse_args()

    catalog = json.loads(args.catalog.read_text())
    econ = json.loads(args.economics.read_text())
    tax = float(catalog["economics"]["tax_policy"]["default_tax_rate"]) if args.tax_rate is None else args.tax_rate
    pricing = compute_roster_pricing(catalog, econ, tax_rate=tax, grid_region=args.grid_region)

    if args.format == "table":
        print(format_table(pricing, tax, args.grid_region))
    elif args.format == "litellm":
        endpoints = {
            "alex-auto": args.dedicated_endpoint,
            "alex-eco": args.eco_endpoint,
            "alex-eco-spare": args.eco_endpoint,
            "alex-vision": args.vision_endpoint,
            "alex-fast": args.dedicated_endpoint,
            "alex-swarm": args.dedicated_endpoint,
            "alex-voice": args.dedicated_endpoint,
        }
        out = {
            "price_version": pricing[0].price_version,
            "tax_rate": tax,
            "grid_region": args.grid_region,
            "model_list": build_litellm_model_list(catalog, pricing, endpoints),
        }
        print(json.dumps(out, indent=2))
    elif args.format == "open-json":
        payload = {
            "initiative": "Alexandria",
            "service": "Alex",
            "price_version": pricing[0].price_version,
            "fair_economics": catalog["economics"],
            "effective_tax_rate": tax,
            "grid_region": args.grid_region,
            "models": [
                {
                    "model_id": p.model_id,
                    "stage": p.stage,
                    "billing_mode": p.billing_mode,
                    "pricing_basis": (
                        "estimated_until_measured_receipt"
                        if "estimated" in p.billing_mode
                        else "measured_hardware_pricing"
                    ),
                    "base_model": p.base_model,
                    "license": p.license,
                    "wh_per_1m_out": round(p.wh_per_1m_out, 2),
                    "gco2e_per_1m_out": round(p.gco2e_per_1m_out, 2),
                    "carbon_usd_per_1m_out": round(p.carbon_usd_per_1m_out, 6),
                    "input_usd_per_1m": round(p.input_usd_per_1m, 6),
                    "cache_read_usd_per_1m": round(p.cache_read_usd_per_1m, 6),
                    "output_usd_per_1m": round(p.output_usd_per_1m, 6),
                    "dedicated_usd_per_gpu_hr": (
                        round((p.dedicated_gpu_sec_pico_usd / PICO_PER_USD) * 3600, 4)
                        if p.dedicated_gpu_sec_pico_usd is not None
                        else None
                    ),
                }
                for p in pricing
            ],
        }
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
