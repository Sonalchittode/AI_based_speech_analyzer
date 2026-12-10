from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Iterable

_PUNCT_RE = re.compile(r"^[^\w']+|[^\w']+$", re.UNICODE)
_FILLERS = frozenset({"uh", "um", "er", "erm", "ah", "uhh", "umm", "hmm", "mm", "eh"})
_DETERMINERS = frozenset({"a", "an", "the", "my", "your", "our", "their", "every"})
_PREPS = frozenset({"in", "on", "at", "by", "for", "with", "from", "into", "about", "between", "through", "during", "without", "of", "to"})
_AUX = frozenset({"am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did", "will", "would", "should", "can", "could", "may", "might", "must"})
_SUBJ = frozenset({"i", "he", "she", "we", "they"})
_CLAUSE_STARTERS = frozenset({"and", "but", "or", "so", "yet", "because", "although", "though", "while", "since", "unless", "until", "if", "when", "however", "therefore", "then"})
_CONJ = frozenset({"and", "but", "or", "because", "although", "though", "while", "since", "if"})
_DISCOURSE = frozenset({"however", "therefore", "moreover", "finally", "first", "second", "next", "actually", "well"})


def _clean(word: str) -> str:
    return _PUNCT_RE.sub("", word).lower()


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _classify(raw_l: str, raw_r: str, gap: float, max_nat: float) -> tuple[str, float, str]:
    l, r = _clean(raw_l), _clean(raw_r)
    ends = raw_l.rstrip().endswith((".", "!", "?"))

    if l and l == r:
        return "repetition", round(_clamp(4.0 + gap * 3.0, 4.0, 8.5), 2), f"Repeated '{l}' after {round(gap*1000)}ms pause; say it once smoothly."
    if l in _FILLERS or r in _FILLERS:
        f = l if l in _FILLERS else r
        return "filler", round(_clamp(3.5 + gap * 3.0, 3.5, 7.5), 2), f"Pause with filler '{f}'; swap for clean silence at a sentence end."
    if l not in _DISCOURSE and (
        l in _DETERMINERS or l in _CONJ or (not ends and r not in _CLAUSE_STARTERS and (l in _PREPS or l in _AUX or l in _SUBJ or l == "not"))
    ):
        return "mid_phrase", round(_clamp(3.0 + max(0.0, gap - 0.22) * 4.0, 3.0, 8.0), 2), f"Mid-phrase pause between '{raw_l}' and '{raw_r}'; say '{l} {r}' together."
    if gap > max_nat:
        return "too_long", round(_clamp(2.0 + (gap - max_nat) * 3.5, 2.0, 6.5), 2), f"Pause lasted {round(gap*1000)}ms; trim to ~400–800ms."
    return "natural", 0.0, ""


def _gemini_feedback(score: float, issues: list[str], annotated: str, api_key: str, model: str) -> dict[str, Any] | None:
    prompt = (
        "You are a speech coach. Return ONLY JSON with keys: summary (string), tips (list of 2-3 strings).\n"
        f"Score: {score}/100\nIssues: {json.dumps(issues[:8])}\nScript: {annotated}"
    )
    body = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"responseMimeType": "application/json", "temperature": 0.3}}
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        parsed = json.loads(raw["candidates"][0]["content"]["parts"][0]["text"])
        return {"summary": str(parsed["summary"]), "tips": list(parsed.get("tips", [])), "annotated_transcript": annotated}
    except (urllib.error.URLError, KeyError, ValueError, TimeoutError):
        return None


def analyze_pauses(
    words: Iterable[Any],
    min_pause_s: float = 0.22,
    max_natural_pause_s: float = 1.40,
    gemini_api_key: str | None = None,
    gemini_model: str = "gemini-2.5-flash",
) -> dict[str, Any]:
    """Return only `score` (0-100) and `feedback` for word-level speech timestamps."""
    items = [
        {"word": str(w["word"] if isinstance(w, dict) else w.word).strip(), "start": float(w["start"] if isinstance(w, dict) else w.start), "end": float(w["end"] if isinstance(w, dict) else w.end)}
        for w in words
        if str(w["word"] if isinstance(w, dict) else w.word).strip()
    ]
    if len(items) < 2:
        return {"score": 100.0, "feedback": {"summary": "Not enough speech to evaluate pauses.", "tips": [], "annotated_transcript": " ".join(i["word"] for i in items)}}

    total_span = max(0.5, items[-1]["end"] - items[0]["start"])
    pause_sum = sum(items[i + 1]["start"] - items[i]["end"] for i in range(len(items) - 1) if items[i + 1]["start"] - items[i]["end"] >= min_pause_s)
    art_wpm = _clamp((len(items) / max(0.4, total_span - pause_sum)) * 60.0, 95.0, 200.0)
    max_nat = max_natural_pause_s * (145.0 / art_wpm)

    penalties, issues, script_parts = 0.0, [], []
    for i in range(len(items) - 1):
        script_parts.append(items[i]["word"])
        gap = items[i + 1]["start"] - items[i]["end"]
        if gap < min_pause_s:
            continue
        cat, pts, tip = _classify(items[i]["word"], items[i + 1]["word"], gap, max_nat)
        tag = "OK" if cat == "natural" else ("TRIM" if cat == "too_long" else "CUT")
        script_parts.append(f"[{tag} {round(gap * 1000)}ms]")
        if pts > 0:
            penalties += pts
            issues.append(tip)
    script_parts.append(items[-1]["word"])

    scale = 25.0 / max(15, len(items))
    ratio_pen = min(15.0, max(0.0, (pause_sum / total_span) - 0.25) * 50.0)
    score = round(_clamp(100.0 - (penalties * scale * 1.6) - ratio_pen, 0.0, 100.0), 1)
    annotated = " ".join(script_parts)

    key = gemini_api_key if gemini_api_key is not None else os.environ.get("GEMINI_API_KEY", "")
    ai_fb = _gemini_feedback(score, issues, annotated, key, gemini_model) if key else None
    if ai_fb is None:
        summary = f"Pause score: {score}/100 with {len(issues)} mistake(s)." if issues else f"Great pacing ({score}/100) with natural pauses."
        ai_fb = {"summary": summary, "tips": list(dict.fromkeys(issues))[:3] or ["Keep grouping phrases smoothly and pausing at clause boundaries."], "annotated_transcript": annotated}

    return {"score": score, "feedback": ai_fb}
