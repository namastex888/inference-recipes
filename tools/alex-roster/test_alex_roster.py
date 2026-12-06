#!/usr/bin/env python3
"""Unit tests verifying Alex Catalog & Fair Economics + Carbon Credit invariants."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from generate_litellm_pricing import (
    RosterInvariantError,
    build_litellm_model_list,
    compute_roster_pricing,
    validate_catalog,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class AlexRosterInvariantTests(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = json.loads((REPO_ROOT / "alex-catalog.json").read_text())
        self.econ = json.loads((REPO_ROOT / "gpu-economics.json").read_text())

    def test_live_catalog_passes_all_invariants(self) -> None:
        validate_catalog(self.catalog)
        pricing = compute_roster_pricing(self.catalog, self.econ, tax_rate=0.15)
        ids = {p.model_id for p in pricing}
        for required in (
            "alex",
            "alex-free",
            "alex-eco",
            "alex-fast",
            "alex-swarm",
            "alex-voice",
            "alex-vision",
            "alex-cx",
            "alex-code",
            "alex-translate",
            "alex-cyber-red",
            "alex-cyber-blue",
            "alex-finops",
            "alex-decide",
            "alex-decide-pro",
            "alex-date",
            "alex-memory-guard",
            "alex-ocr-triage",
            "alex-turn",
            "alex-embed-v1",
            "alex-embed-omni-v1",
            "alex-rerank",
            "alex-ocr",
            "alex-stt",
            "alex-guard",
        ):
            self.assertIn(required, ids)

    def test_fish_audio_and_internal_models_never_emit_to_public_litellm(self) -> None:
        pricing = compute_roster_pricing(self.catalog, self.econ, tax_rate=0.15)
        model_list = build_litellm_model_list(
            self.catalog,
            pricing,
            {
                "alex-eco": "http://eco:4100/v1",
                "alex-vision": "http://vis:4101/v1",
                "alex-fast": "http://ded:4102/v1",
                "alex-swarm": "http://ded:4102/v1",
                "alex-voice": "http://ded:4102/v1",
            },
        )
        emitted = {m["model_name"] for m in model_list}
        for forbidden in ("alex-tts-pt", "alex-tts-en", "alex-q8", "alex-dflash2", "alex-pii"):
            self.assertNotIn(forbidden, emitted)
        self.assertIn("alex", emitted)
        self.assertIn("alex-free", emitted)
        self.assertIn("alex-cx", emitted)

        by_name = {m["model_name"]: m for m in model_list}
        # LiteLLM v1.112.2 requires pricing in litellm_params (not only model_info) for DB /model/new persistence!
        self.assertGreater(by_name["alex-eco"]["litellm_params"]["input_cost_per_token"], 0.0)
        self.assertGreater(by_name["alex-eco"]["litellm_params"]["output_cost_per_token"], 0.0)
        self.assertGreater(by_name["alex-eco"]["litellm_params"]["cache_read_input_token_cost"], 0.0)
        self.assertEqual(by_name["alex-free"]["litellm_params"]["output_cost_per_token"], 0.0)

    def test_license_gate_rejects_nc_or_unknown_in_public_roster(self) -> None:
        bad = copy.deepcopy(self.catalog)
        bad["public_roster"][0]["weights"]["license"] = "fish-audio-research-license"
        with self.assertRaises(RosterInvariantError):
            validate_catalog(bad)

        bad2 = copy.deepcopy(self.catalog)
        bad2["public_roster"][0]["weights"]["license"] = "cc-by-nc-4.0"
        with self.assertRaises(RosterInvariantError):
            validate_catalog(bad2)

    def test_immutable_embedding_requires_version_suffix(self) -> None:
        bad = copy.deepcopy(self.catalog)
        for entry in bad["public_roster"]:
            if entry["model_id"] == "alex-embed-v1":
                entry["model_id"] = "alex-embed"
        with self.assertRaises(RosterInvariantError):
            validate_catalog(bad)

    def test_alex_free_charges_zero_to_user_but_tracks_energy_and_carbon(self) -> None:
        pricing = {p.model_id: p for p in compute_roster_pricing(self.catalog, self.econ, tax_rate=0.15)}
        free = pricing["alex-free"]
        self.assertEqual(free.input_pico_usd_per_token, 0)
        self.assertEqual(free.cache_read_pico_usd_per_token, 0)
        self.assertEqual(free.output_pico_usd_per_token, 0)
        self.assertGreater(free.wh_per_1m_out, 10.0)
        self.assertGreater(free.gco2e_per_1m_out, 1.0)
        self.assertGreater(free.carbon_usd_per_1m_out, 0.0)

    def test_all_llms_stay_on_qwen4_while_aligning_hardware(self) -> None:
        for entry in self.catalog["public_roster"]:
            if entry["class"] in ("auto_orchestrated", "llm_tier", "llm_specialist_seed"):
                self.assertEqual(entry["weights"]["repo"], "Qwen/Qwen4-35B-A3B")
                self.assertIn("min_per_stream_tps", entry["speed_sla"])

    def test_auto_router_policy_enforces_cache_aware_hysteresis(self) -> None:
        policy = self.catalog["auto_router_policy"]
        self.assertEqual(policy["model_id"], "alex")
        self.assertEqual(policy["decision_engine"], "alex-decide")
        self.assertGreaterEqual(policy["thesis_1_cache_aware_hysteresis"]["sticky_threshold_tokens"], 2048)

    def test_carbon_credits_labelled_proposal_until_public_receipt_exists(self) -> None:
        bad = copy.deepcopy(self.catalog)
        bad["economics"]["carbon_credits"]["status"] = "live"
        bad["economics"]["carbon_credits"]["first_public_retirement_receipt_url"] = None
        with self.assertRaises(RosterInvariantError):
            validate_catalog(bad)

        bad_enabled = copy.deepcopy(self.catalog)
        bad_enabled["economics"]["carbon_credits"]["enabled"] = True
        bad_enabled["economics"]["carbon_credits"]["first_public_retirement_receipt_url"] = None
        with self.assertRaises(RosterInvariantError):
            validate_catalog(bad_enabled)

    def test_por_dentro_tax_and_brazil_grid_carbon_delta(self) -> None:
        p0 = {p.model_id: p for p in compute_roster_pricing(self.catalog, self.econ, tax_rate=0.0, grid_region="GLOBAL_CONSERVATIVE")}
        p15 = {p.model_id: p for p in compute_roster_pricing(self.catalog, self.econ, tax_rate=0.15, grid_region="GLOBAL_CONSERVATIVE")}
        pbr = {p.model_id: p for p in compute_roster_pricing(self.catalog, self.econ, tax_rate=0.0, grid_region="BR")}

        # Por-dentro gross-up: p15 == p0 / (1 - 0.15)
        ratio = p15["alex-eco"].output_pico_usd_per_token / p0["alex-eco"].output_pico_usd_per_token
        self.assertAlmostEqual(ratio, 1.0 / 0.85, places=4)
        # Brazil clean hydro grid has <1/4 the gCO2e/1M of global conservative grid
        self.assertLess(pbr["alex-eco"].gco2e_per_1m_out, p0["alex-eco"].gco2e_per_1m_out * 0.3)

    def test_determinism_of_price_version(self) -> None:
        a = compute_roster_pricing(self.catalog, self.econ, tax_rate=0.15)
        b = compute_roster_pricing(self.catalog, self.econ, tax_rate=0.15)
        self.assertEqual(a[0].price_version, b[0].price_version)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
