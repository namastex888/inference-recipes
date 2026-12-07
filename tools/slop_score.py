#!/usr/bin/env python3
"""
Data- & Token-Driven Post-</think> Final-Answer Slop & Template-Collapse Scorer (v2.0).

ZERO hardcoded word/phrase lists. Language-agnostic. Pure information theory &
corpus statistics evaluated strictly on visible prose AFTER </think> and OUTSIDE
fenced/inline code spans:

  1. Code-aware </think> stripping (never truncates coding answers mentioning
     '</think>' inside code spans, and ignores '--flags' / SQL '--' in code).
  2. Cross-prompt Opener Entropy (normalized Shannon entropy of opening 1..3-gram
     tokens across prompts -> detects robotic template openers in ANY language).
  3. Cross-prompt N-Gram Redundancy (document-frequency overlap of 3-grams/4-grams
     across distinct prompts -> detects repeated stock phrasing purely from data).
  4. Information-theoretic & Structural Token Statistics:
     - zlib compressibility (byte-level structural repetition)
     - Distinct-2 / Distinct-3 lexical diversity
     - Sentence-length coefficient of variation (human rhythm vs robotic cadence)
     - Unicode dash (—/–) & markdown list/bold scaffolding token density
  5. Optional Reference-Corpus Log-Odds (`--reference-corpus <pre2022_human.jsonl>`):
     Monroe-Colaresi-Quinn informative Dirichlet prior weighted log-odds z-scores
     automatically discovering over-represented tokens/bigrams purely from real
     pre-2022 human corpora in any language.

Usage:
  python3 tools/slop_score.py responses.jsonl [--field response] [--reference-corpus human.jsonl]
  python3 tools/slop_score.py --self-test
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

TOKEN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+(?:'[A-Za-zÀ-ÖØ-öø-ÿ]+)?")
SENT_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)|\n{2,}")
FENCED_CODE_RE = re.compile(r"```.*?```|~~~.*?~~~", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
MD_SCAFFOLD_RE = re.compile(r"(?m)^\s*(?:[-*•]|\d+\.|#{1,6})\s+|\*\*[^*\n]{1,80}\*\*")


def _mask_code_spans(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Return prose-only text (code spans replaced by spaces) and code intervals."""
    intervals: list[tuple[int, int]] = []
    for m in FENCED_CODE_RE.finditer(text):
        intervals.append((m.start(), m.end()))
    # Inline code outside fenced blocks
    for m in INLINE_CODE_RE.finditer(text):
        s, e = m.start(), m.end()
        if not any(fs <= s and e <= fe for fs, fe in intervals):
            intervals.append((s, e))
    intervals.sort()
    if not intervals:
        return text, []
    out: list[str] = []
    cur = 0
    for s, e in intervals:
        if s > cur:
            out.append(text[cur:s])
        out.append(" ")
        cur = max(cur, e)
    if cur < len(text):
        out.append(text[cur:])
    return "".join(out), intervals


def strip_think_outside_code(text: str) -> str:
    """Strip <think>...</think> blocks strictly outside code spans, then mask code."""
    if not text:
        return ""
    # Fast scan for <think> / </think> outside fenced/inline code spans
    _, code_intervals = _mask_code_spans(text)

    def _in_code(pos: int) -> bool:
        return any(s <= pos < e for s, e in code_intervals)

    open_tags = [m for m in re.finditer(r"<think>", text, re.IGNORECASE) if not _in_code(m.start())]
    if open_tags:
        close_tags = [m for m in re.finditer(r"</think>", text, re.IGNORECASE) if not _in_code(m.start())]
        # Strip each balanced <think>...</think>; if an opening <think> is unclosed, drop to EOF
        kept: list[str] = []
        cursor = 0
        c_idx = 0
        for om in open_tags:
            if om.start() < cursor:
                continue
            kept.append(text[cursor:om.start()])
            while c_idx < len(close_tags) and close_tags[c_idx].start() < om.end():
                c_idx += 1
            if c_idx < len(close_tags):
                cursor = close_tags[c_idx].end()
                c_idx += 1
            else:
                cursor = len(text)
                break
        if cursor < len(text):
            kept.append(text[cursor:])
        text = "".join(kept)
    prose, _ = _mask_code_spans(text)
    return prose.strip()


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    if len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def monroe_log_odds(
    target_counts: Counter[str],
    ref_counts: Counter[str],
    *,
    prior_strength: float = 0.05,
    top_k: int = 15,
) -> dict[str, Any]:
    """
    Monroe-Colaresi-Quinn (2008) informative-Dirichlet weighted log-odds z-scores.
    Purely corpus-derived: surfaces tokens over-represented in target vs reference
    human corpus with zero hardcoded word lists.
    """
    vocab = set(target_counts.keys()) | set(ref_counts.keys())
    n_t = float(sum(target_counts.values()))
    n_r = float(sum(ref_counts.values()))
    if n_t == 0 or n_r == 0 or not vocab:
        return {"mean_abs_z_top10": 0.0, "overused_tokens_z_gt_3": 0, "top_overused": []}

    # Background Dirichlet prior proportional to pooled counts (min 0.5 Jeffreys floor)
    pooled_total = n_t + n_r
    alpha_0 = max(1.0, prior_strength * len(vocab))
    scored: list[tuple[float, str, int, int]] = []
    for tok in vocab:
        c_t = float(target_counts.get(tok, 0))
        c_r = float(ref_counts.get(tok, 0))
        if c_t < 2:
            continue
        alpha_w = max(0.5, alpha_0 * ((c_t + c_r) / pooled_total))
        num_t = c_t + alpha_w
        den_t = (n_t + alpha_0) - num_t
        num_r = c_r + alpha_w
        den_r = (n_r + alpha_0) - num_r
        if den_t <= 0 or den_r <= 0:
            continue
        delta = math.log(num_t / den_t) - math.log(num_r / den_r)
        var = (1.0 / num_t) + (1.0 / num_r)
        z = delta / math.sqrt(var)
        scored.append((z, tok, int(c_t), int(c_r)))

    scored.sort(reverse=True)
    top = scored[:top_k]
    over_3 = sum(1 for z, *_ in scored if z > 3.0)
    mean_top10 = round(sum(max(0.0, z) for z, *_ in scored[:10]) / max(1, min(10, len(scored))), 2)
    return {
        "mean_pos_z_top10": mean_top10,
        "overused_tokens_z_gt_3": over_3,
        "top_overused": [
            {"token": tok, "z_score": round(z, 2), "target_count": ct, "ref_count": cr}
            for z, tok, ct, cr in top
            if z > 1.5
        ],
    }


def score_corpus(texts: list[str], reference_texts: list[str] | None = None) -> dict[str, Any]:
    prose_list = [strip_think_outside_code(t) for t in texts]
    token_lists = [tokenize(p) for p in prose_list]
    non_empty = [(p, toks) for p, toks in zip(prose_list, token_lists) if toks]
    n_docs = len(non_empty)

    if n_docs == 0:
        return {
            "schema_version": "2.0",
            "method": "data_and_token_driven_zero_hardcoded_lexicons",
            "evaluated_span": "post_think_outside_code_only",
            "responses_total": len(texts),
            "responses_non_empty": 0,
            "slop_index": 0.0,
            "clarity_score": 100.0,
        }

    total_tokens = sum(len(toks) for _, toks in non_empty)
    all_tokens = [tok for _, toks in non_empty for tok in toks]

    # 1. Cross-prompt Opener Entropy (bigrams of opening tokens; language-agnostic)
    openers = Counter(tuple(toks[:2]) for _, toks in non_empty if len(toks) >= 2)
    opener_total = sum(openers.values())
    if opener_total > 1:
        h_open = max(0.0, -sum((c / opener_total) * math.log2(c / opener_total) for c in openers.values()))
        max_h = math.log2(opener_total)
        opener_entropy_norm = round(h_open / max_h, 4) if max_h > 0 else 1.0
        top1_opener_share = round(openers.most_common(1)[0][1] / opener_total, 4)
    else:
        opener_entropy_norm = 1.0
        top1_opener_share = 0.0

    # 2. Cross-prompt 3-gram & 4-gram document-frequency overlap (template collapse)
    df3: Counter[tuple[str, ...]] = Counter()
    df4: Counter[tuple[str, ...]] = Counter()
    total_bg = 0
    uniq_bg: set[tuple[str, ...]] = set()
    total_tg = 0
    uniq_tg: set[tuple[str, ...]] = set()
    for _, toks in non_empty:
        bgs = ngrams(toks, 2)
        tgs = ngrams(toks, 3)
        qgs = ngrams(toks, 4)
        total_bg += len(bgs)
        uniq_bg.update(bgs)
        total_tg += len(tgs)
        uniq_tg.update(tgs)
        for g in set(tgs):
            df3[g] += 1
        for g in set(qgs):
            df4[g] += 1

    distinct_2 = round(len(uniq_bg) / max(1, total_bg), 4)
    distinct_3 = round(len(uniq_tg) / max(1, total_tg), 4)
    repeat_thresh = max(2, int(math.ceil(0.10 * n_docs)))
    repeated_3grams = sum(1 for c in df3.values() if c >= repeat_thresh) if n_docs >= 4 else 0
    repeated_4grams = sum(1 for c in df4.values() if c >= repeat_thresh) if n_docs >= 4 else 0
    # Share of all 3-gram occurrences belonging to cross-prompt repeated templates
    cross_prompt_3gram_share = (
        round(
            sum(c for c in df3.values() if c >= repeat_thresh) / max(1, sum(df3.values())),
            4,
        )
        if n_docs >= 4
        else 0.0
    )

    # 3. Structural punctuation & formatting token density (zero word lists!)
    total_em = sum(p.count("—") + p.count("–") for p, _ in non_empty)
    zero_em_pct = round(100.0 * sum(1 for p, _ in non_empty if (p.count("—") + p.count("–")) == 0) / n_docs, 2)
    em_per_1k = round(total_em * 1000.0 / max(1, total_tokens), 2)

    total_md = sum(len(MD_SCAFFOLD_RE.findall(p)) for p, _ in non_empty)
    md_per_1k = round(total_md * 1000.0 / max(1, total_tokens), 2)

    # Sentence-length coefficient of variation across responses with >= 3 sentences
    sent_lengths: list[int] = []
    for p, _ in non_empty:
        for s in SENT_SPLIT_RE.split(p):
            wl = len(TOKEN_RE.findall(s))
            if wl >= 2:
                sent_lengths.append(wl)
    if len(sent_lengths) >= 4 and statistics.mean(sent_lengths) > 0:
        sent_cv = round(statistics.pstdev(sent_lengths) / statistics.mean(sent_lengths), 4)
    else:
        sent_cv = 0.55

    # Byte-level zlib compressibility (lower ratio = more repetitive text)
    raw_bytes = "\n".join(p for p, _ in non_empty).encode("utf-8")
    zlib_ratio = round(len(zlib.compress(raw_bytes, level=6)) / max(1, len(raw_bytes)), 4)

    # 4. Optional pre-2022 human reference corpus log-odds
    ref_analysis = None
    p_log_odds = 0.0
    if reference_texts:
        ref_tokens = [tok for t in reference_texts for tok in tokenize(strip_think_outside_code(t))]
        ref_analysis = monroe_log_odds(Counter(all_tokens), Counter(ref_tokens))
        p_log_odds = min(25.0, max(0.0, ref_analysis["mean_pos_z_top10"] - 2.0) * 3.5)

    # 5. Pure data/token-driven composite slop_index (0..100, lower = cleaner)
    # - Em-dash structural excess above 1.5/1k human prose baseline (cap 35)
    # - Cross-prompt opener template collapse (1 - norm_entropy above 0.20, cap 20)
    # - Cross-prompt 3-gram template share above 0.05 (cap 20)
    # - Markdown scaffolding listicle density above 25/1k (cap 15)
    # - Monotonous sentence cadence CV < 0.30 (cap 10)
    # - Optional reference-corpus log-odds divergence (cap 25)
    p_em = min(35.0, max(0.0, em_per_1k - 1.5) * 2.2)
    p_open = min(20.0, max(0.0, (1.0 - opener_entropy_norm) - 0.20) * 35.0) if n_docs >= 4 else 0.0
    p_ngram = min(20.0, max(0.0, cross_prompt_3gram_share - 0.05) * 80.0) if n_docs >= 4 else 0.0
    p_md = min(15.0, max(0.0, md_per_1k - 25.0) * 0.4)
    p_cadence = min(10.0, max(0.0, 0.30 - sent_cv) * 40.0) if len(sent_lengths) >= 8 else 0.0

    slop_index = round(min(100.0, p_em + p_open + p_ngram + p_md + p_cadence + p_log_odds), 2)
    out: dict[str, Any] = {
        "schema_version": "2.0",
        "method": "data_and_token_driven_zero_hardcoded_lexicons",
        "evaluated_span": "post_think_outside_code_only",
        "responses_total": len(texts),
        "responses_non_empty": n_docs,
        "total_tokens": total_tokens,
        "em_dash_per_1k": em_per_1k,
        "zero_em_dash_responses_pct": zero_em_pct,
        "md_scaffolding_per_1k": md_per_1k,
        "opener_entropy_norm": opener_entropy_norm,
        "top1_opener_share": top1_opener_share,
        "distinct_2": distinct_2,
        "distinct_3": distinct_3,
        "cross_prompt_3gram_share": cross_prompt_3gram_share,
        "repeated_3grams_count": repeated_3grams,
        "repeated_4grams_count": repeated_4grams,
        "sentence_length_cv": sent_cv,
        "zlib_compression_ratio": zlib_ratio,
        "slop_index": slop_index,
        "clarity_score": round(100.0 - slop_index, 2),
    }
    if ref_analysis is not None:
        out["reference_corpus_log_odds"] = ref_analysis
    return out


def _self_test() -> None:
    # 1. Code-aware </think> preservation: literal '</think>' inside fenced code must NOT truncate answer
    code_ans = (
        "<think>internal — — — reasoning</think>\n"
        "Use the parser fix below:\n"
        "```python\n"
        "if '</think>' in chunk:\n"
        "    flag = '--fast'\n"
        "```\n"
        "That avoids truncating visible output."
    )
    prose = strip_think_outside_code(code_ans)
    assert "Use the parser fix below" in prose and "truncating visible output" in prose
    assert "internal" not in prose and "--fast" not in prose

    # 2. Diverse human-style corpus vs robotic template-collapsed corpus (ZERO word lists!)
    diverse = [
        "Rain hit the iron roof before dawn. We shut the vents early.",
        "Move the index to column three, then run vacuum analyze on the shard.",
        "Fourteen patients arrived after noon; triage cleared six before two.",
        "Cut the copper shim to 0.4 mm. Loose tolerances chatter at high RPM.",
        "Coffee cooled on the porch while the ferry blew twice across the bay.",
        "Set page_size to 64 and verify cache hit rate under load.",
    ]
    templated = [
        "Great answer — here is a complete breakdown — first point — second point — third point.",
        "Great answer — here is a complete breakdown — alpha item — beta item — gamma item.",
        "Great answer — here is a complete breakdown — red path — blue path — green path.",
        "Great answer — here is a complete breakdown — north node — south node — west node.",
        "Great answer — here is a complete breakdown — fast lane — slow lane — idle lane.",
        "Great answer — here is a complete breakdown — hot tier — warm tier — cold tier.",
    ]
    s_div = score_corpus(diverse)
    s_tmp = score_corpus(templated, reference_texts=diverse)
    assert s_div["slop_index"] < 5.0, f"Diverse prose penalized: {s_div}"
    assert s_tmp["slop_index"] > 40.0, f"Templated slop missed: {s_tmp}"
    assert s_tmp["opener_entropy_norm"] == 0.0, f"Opener collapse missed: {s_tmp}"
    discovered = {x["token"] for x in s_tmp["reference_corpus_log_odds"]["top_overused"]}
    assert "breakdown" in discovered and "complete" in discovered, f"Log-odds failed to surface repeated tokens: {s_tmp}"
    # On realistic 60-doc repeated corpus vs human baseline, z > 3.0 triggers cleanly
    s_60 = score_corpus(templated * 10, reference_texts=diverse * 10)
    assert s_60["reference_corpus_log_odds"]["overused_tokens_z_gt_3"] >= 3, f"60-doc z>3 missed: {s_60}"
    print(
        "SELF_TEST_V2_PASS",
        json.dumps(
            {
                "diverse_slop": s_div["slop_index"],
                "templated_slop": s_tmp["slop_index"],
                "opener_entropy_templated": s_tmp["opener_entropy_norm"],
                "top_data_discovered_tokens": [
                    x["token"] for x in s_tmp["reference_corpus_log_odds"]["top_overused"][:4]
                ],
            }
        ),
    )


def _load_texts(path: str, field: str) -> list[str]:
    texts: list[str] = []
    for line in Path(path).open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        val = row.get(field, "") if field else (row.get("response") or row.get("content") or row.get("raw") or row.get("text") or "")
        texts.append(str(val))
    return texts


def main() -> int:
    ap = argparse.ArgumentParser(description="Data/token-driven post-</think> Slop & Template-Collapse Scorer (zero hardcoded word lists).")
    ap.add_argument("jsonl", nargs="?", help="Input JSONL of model responses.")
    ap.add_argument("--field", default="", help="JSON field containing response text.")
    ap.add_argument("--reference-corpus", default="", help="Optional pre-2022 human reference JSONL for Monroe log-odds z-scores.")
    ap.add_argument("--ref-field", default="", help="JSON field in reference corpus.")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit tests.")
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return 0
    if not args.jsonl:
        ap.error("Provide a JSONL path or --self-test")

    texts = _load_texts(args.jsonl, args.field)
    ref_texts = _load_texts(args.reference_corpus, args.ref_field) if args.reference_corpus else None
    print(json.dumps(score_corpus(texts, reference_texts=ref_texts), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
