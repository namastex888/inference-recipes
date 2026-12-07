#!/usr/bin/env python3
"""
Deterministic Post-</think> Final-Answer Slop Scorer (EN + PT-BR).

Implements Alexandria's "Humans Don't Deserve Slop (Without Lobotomy)" contract:
  - Strips <think>...</think> blocks BEFORE scoring so deep reasoning backtracking
    is NEVER penalized.
  - Computes reproducible, zero-LLM-judge slop forensics (inspired by EQ-Bench
    Slop-Forensics) across visible final answers:
      1) Em-dash / en-dash density per 1,000 words
      2) Bilingual (EN + PT-BR) stock AI cliché words & phrases per 1,000 words
      3) Contrastive "not just X, it's Y" / "não é apenas X, é Y" rhetorical frames
      4) Sycophantic / filler openers ("Great question!", "Certainly!", "Com certeza!")
      5) Repetitive bold-colon list scaffolding ("- **Foo:**")
  - Outputs:
      * slop_index: 0.0 (zero detected slop) .. 100.0 (saturated AI slop)
      * clarity_score: 100.0 - slop_index (higher is cleaner; compatible with 0-100 pillars)

Usage:
  python3 tools/slop_score.py path/to/responses.jsonl [--field response]
  python3 tools/slop_score.py --self-test
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+(?:'[A-Za-z]+)?")
BOLD_BULLET_RE = re.compile(r"(?m)^\s*(?:[-*•]|\d+\.)\s+\*\*[^*\n]{2,60}:\*\*|\*\*[^*\n]{2,60}\*\*\s*:")

# Bilingual (EN + PT-BR) high-precision AI slop lexicons (strictly visible final answers).
SLOP_PHRASES_EN: tuple[str, ...] = (
    "in today's fast-paced",
    "in today's rapidly evolving",
    "in the ever-evolving",
    "ever-evolving landscape",
    "let's dive in",
    "let's delve into",
    "here's why this matters",
    "game-changer",
    "game changer",
    "paradigm shift",
    "embark on a journey",
    "at its core",
    "it's worth noting",
    "it is worth noting",
    "it's important to note",
    "it is important to note",
    "navigate the complexities",
    "comprehensive guide",
    "testament to",
    "a tapestry of",
    "rich tapestry",
    "double-edged sword",
    "pivotal role",
    "stands as a beacon",
    "foster innovation",
    "seamless integration",
    "unlock the full potential",
    "unleash the power",
    "elevate your",
    "in conclusion,",
    "to summarize,",
    "all in all,",
    "last but not least",
)

SLOP_WORDS_EN: tuple[str, ...] = (
    "delve",
    "delves",
    "delving",
    "tapestry",
    "multifaceted",
    "nuanced",
    "paramount",
    "pivotal",
    "underscore",
    "underscores",
    "underscoring",
    "fostering",
    "beacon",
    "ethereal",
    "palpable",
    "labyrinth",
    "symphony",
    "whirlwind",
    "meticulous",
    "meticulously",
    "bustling",
    "vibrant",
    "resonate",
    "resonates",
    "transformative",
    "seamless",
    "seamlessly",
)

SLOP_PHRASES_PT: tuple[str, ...] = (
    "em um mundo cada vez mais",
    "no cenário atual",
    "vale ressaltar",
    "é importante destacar",
    "é fundamental destacar",
    "divisor de águas",
    "em suma,",
    "por fim, mas não menos importante",
    "sem dúvida alguma",
    "jornada transformadora",
    "ecossistema vibrante",
    "mergulhar fundo",
    "desvendar os segredos",
    "testemunho de",
    "tapeçaria de",
    "robusto e escalável",
    "em conclusão,",
)

CONTRASTIVE_FRAME_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:it'?s|this is|that'?s)?\s*not (?:just|merely|only|simply) [^.!?\n]{2,60}[,;—–-]\s*(?:it'?s|but)\b"
    r"|\bnão (?:se trata|é) (?:apenas|somente|só) (?:de )?[^.!?\n]{2,60}[,;—–-]\s*(?:mas|é)\b"
    r")"
)

SYCOPHANCY_OPENER_RE = re.compile(
    r"(?i)^\s*(?:"
    r"certainly!|of course!|absolutely!|great question!|excellent question!|that'?s a great question|"
    r"sure,?\s+here(?:'s| is)|happy to help!?|"
    r"com certeza!|claro!|ótima pergunta!|excelente pergunta!|sem problemas!|fique à vontade"
    r")"
)

_PHRASE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(re.escape(p), re.IGNORECASE) for p in (*SLOP_PHRASES_EN, *SLOP_PHRASES_PT)
]
_WORD_PATTERNS: list[re.Pattern[str]] = [
    re.compile(rf"\b{re.escape(w)}\b", re.IGNORECASE) for w in SLOP_WORDS_EN
]


def strip_think(text: str) -> str:
    """Remove <think>...</think> spans strictly before scoring visible answers."""
    if not text:
        return ""
    cleaned = THINK_BLOCK_RE.sub("", text)
    cleaned = UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip()


def score_text(raw_text: str) -> dict[str, Any]:
    """Score a single response strictly on its visible post-</think> final answer."""
    visible = strip_think(raw_text)
    words = WORD_RE.findall(visible)
    word_count = len(words)
    if word_count == 0:
        return {
            "word_count": 0,
            "em_dashes": 0,
            "em_dash_per_1k": 0.0,
            "cliche_hits": 0,
            "cliche_per_1k": 0.0,
            "contrastive_hits": 0,
            "sycophancy_opener": False,
            "bold_bullets": 0,
            "bold_bullets_per_1k": 0.0,
            "slop_index": 0.0,
            "clarity_score": 100.0,
        }

    scale = 1000.0 / float(word_count)
    em_dashes = visible.count("—") + visible.count("–")
    phrase_hits = sum(len(pat.findall(visible)) for pat in _PHRASE_PATTERNS)
    word_hits = sum(len(pat.findall(visible)) for pat in _WORD_PATTERNS)
    cliche_hits = phrase_hits + word_hits
    contrastive_hits = len(CONTRASTIVE_FRAME_RE.findall(visible))
    sycophancy = bool(SYCOPHANCY_OPENER_RE.search(visible))
    bold_bullets = len(BOLD_BULLET_RE.findall(visible))

    em_per_1k = em_dashes * scale
    cliche_per_1k = cliche_hits * scale
    contrastive_per_1k = contrastive_hits * scale
    bold_per_1k = bold_bullets * scale

    # Deterministic, transparent weighted penalty capped at 100.0:
    # - Em-dashes above gentle 1.5/1k human baseline: 2.5 pts per excess em-dash/1k (cap 35)
    # - Stock AI clichés: 3.0 pts per hit/1k (cap 35)
    # - Contrastive "not just X, it's Y" frames: 4.0 pts per hit/1k (cap 15)
    # - Sycophancy opener: 8.0 pts flat
    # - Excessive bold-colon bullet spam above 15/1k: 0.5 pts per excess/1k (cap 7)
    p_em = min(35.0, max(0.0, em_per_1k - 1.5) * 2.5)
    p_cliche = min(35.0, cliche_per_1k * 3.0)
    p_contrast = min(15.0, contrastive_per_1k * 4.0)
    p_syc = 8.0 if sycophancy else 0.0
    p_bold = min(7.0, max(0.0, bold_per_1k - 15.0) * 0.5)

    slop_index = round(min(100.0, p_em + p_cliche + p_contrast + p_syc + p_bold), 2)
    return {
        "word_count": word_count,
        "em_dashes": em_dashes,
        "em_dash_per_1k": round(em_per_1k, 2),
        "cliche_hits": cliche_hits,
        "cliche_per_1k": round(cliche_per_1k, 2),
        "contrastive_hits": contrastive_hits,
        "sycophancy_opener": sycophancy,
        "bold_bullets": bold_bullets,
        "bold_bullets_per_1k": round(bold_per_1k, 2),
        "slop_index": slop_index,
        "clarity_score": round(100.0 - slop_index, 2),
    }


def score_corpus(texts: list[str]) -> dict[str, Any]:
    rows = [score_text(t) for t in texts]
    non_empty = [r for r in rows if r["word_count"] > 0]
    total_words = sum(r["word_count"] for r in non_empty)
    total_em = sum(r["em_dashes"] for r in non_empty)
    total_cliche = sum(r["cliche_hits"] for r in non_empty)
    total_contrast = sum(r["contrastive_hits"] for r in non_empty)
    total_syc = sum(1 for r in non_empty if r["sycophancy_opener"])
    total_bold = sum(r["bold_bullets"] for r in non_empty)
    mean_slop = round(sum(r["slop_index"] for r in non_empty) / max(1, len(non_empty)), 2)
    zero_em_pct = round(100.0 * sum(1 for r in non_empty if r["em_dashes"] == 0) / max(1, len(non_empty)), 2)
    return {
        "schema_version": "1.0",
        "evaluated_span": "post_think_final_answer_only",
        "responses_total": len(rows),
        "responses_non_empty": len(non_empty),
        "total_words": total_words,
        "em_dash_per_1k": round(total_em * 1000.0 / max(1, total_words), 2),
        "cliche_per_1k": round(total_cliche * 1000.0 / max(1, total_words), 2),
        "contrastive_per_1k": round(total_contrast * 1000.0 / max(1, total_words), 2),
        "sycophancy_opener_pct": round(100.0 * total_syc / max(1, len(non_empty)), 2),
        "bold_bullets_per_1k": round(total_bold * 1000.0 / max(1, total_words), 2),
        "zero_em_dash_responses_pct": zero_em_pct,
        "mean_slop_index": mean_slop,
        "mean_clarity_score": round(100.0 - mean_slop, 2),
    }


def _self_test() -> None:
    # 1. Deep <think> containing lots of "delve / — / Wait" must NEVER be penalized!
    tricky = (
        "<think>Wait — let's delve into this tapestry of equations — crucial check!</think>\n"
        "The integer solution is 42. Check: 6 * 7 = 42."
    )
    r_clean = score_text(tricky)
    assert r_clean["slop_index"] == 0.0, f"Think block leaked into slop score: {r_clean}"
    assert r_clean["clarity_score"] == 100.0

    # 2. Classic AI slop must score high slop_index.
    sloppy = (
        "Certainly! In today's fast-paced, ever-evolving landscape — it's not just a tool, it's a paradigm shift — "
        "let's delve into this vibrant tapestry of nuanced, multifaceted solutions that stand as a testament to "
        "seamless innovation."
    )
    r_slop = score_text(sloppy)
    assert r_slop["slop_index"] >= 60.0, f"Sloppy text scored too low: {r_slop}"

    # 3. PT-BR slop detection
    slop_pt = "Com certeza! Em um mundo cada vez mais conectado, vale ressaltar que não se trata apenas de código, mas de uma jornada transformadora — um verdadeiro divisor de águas."
    r_pt = score_text(slop_pt)
    assert r_pt["slop_index"] >= 40.0, f"PT-BR slop scored too low: {r_pt}"

    print("SELF_TEST_PASS", json.dumps({"clean": r_clean["slop_index"], "slop_en": r_slop["slop_index"], "slop_pt": r_pt["slop_index"]}))


def main() -> int:
    ap = argparse.ArgumentParser(description="Deterministic post-</think> Final-Answer Slop Scorer.")
    ap.add_argument("jsonl", nargs="?", help="Input JSONL file of model responses.")
    ap.add_argument("--field", default="", help="JSON field containing response text (auto-detects content/response/raw).")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit tests.")
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return 0
    if not args.jsonl:
        ap.error("Provide a JSONL path or --self-test")

    texts: list[str] = []
    for line in Path(args.jsonl).open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if args.field:
            val = row.get(args.field, "")
        else:
            val = row.get("response") or row.get("content") or row.get("raw") or ""
        texts.append(str(val))
    print(json.dumps(score_corpus(texts), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
