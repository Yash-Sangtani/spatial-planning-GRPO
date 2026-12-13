"""Summarize completion lengths to choose a generation cap.

Rule from the project plan: set the cap near the 75th percentile (p75) of the
base model's completion length. Caveat: completions that hit max_tokens are
censored, so their true length is unknown. If many are censored, p75 is only
a lower bound, and the run must be repeated with a larger max_tokens.
"""

from __future__ import annotations

import math
from collections import defaultdict

CAPS = (512, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384)
CENSOR_WARN = 0.25


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile, q in [0, 100]."""
    if not values:
        return float("nan")
    s = sorted(values)
    k = max(0, math.ceil(q / 100 * len(s)) - 1)
    return float(s[k])


def round_up(x: float, step: int = 256) -> int:
    return int(math.ceil(x / step) * step)


def _group_summary(recs: list[dict], max_tokens: int) -> dict:
    n = len(recs)
    lengths = [r["n_tokens"] for r in recs]
    truncated = sum(r["truncated"] for r in recs) / n
    solved = sum(r["solved"] for r in recs) / n
    correct_lengths = [r["n_tokens"] for r in recs if r["solved"]]
    caps = {}
    for cap in CAPS:
        if cap > max_tokens:
            break
        caps[cap] = {
            # fraction that would finish under this cap
            "finished": sum((not r["truncated"]) and r["n_tokens"] <= cap for r in recs) / n,
            # solve rate if we had cut generation at this cap
            "solved": sum(r["solved"] and r["n_tokens"] <= cap for r in recs) / n,
        }
    p75 = percentile(lengths, 75)
    return {
        "n": n,
        "solve_rate": solved,
        "truncation_rate": truncated,
        "censored_warning": truncated > CENSOR_WARN,
        "p50": percentile(lengths, 50),
        "p75": p75,
        "p90": percentile(lengths, 90),
        "p95": percentile(lengths, 95),
        "max": max(lengths),
        "p75_correct_only": percentile(correct_lengths, 75),
        "recommended_cap": round_up(p75),
        "caps": caps,
    }


def summarize(records: list[dict], max_tokens: int) -> dict:
    """records: dicts with mode, difficulty, n_tokens, truncated, solved."""
    by_mode: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_mode[r["mode"]].append(r)
    out = {}
    for mode, recs in sorted(by_mode.items()):
        by_diff: dict[int, list[dict]] = defaultdict(list)
        for r in recs:
            by_diff[r["difficulty"]].append(r)
        out[mode] = {
            "all": _group_summary(recs, max_tokens),
            "by_difficulty": {d: _group_summary(v, max_tokens) for d, v in sorted(by_diff.items())},
        }
    return out


def to_markdown(summary: dict) -> str:
    lines = []
    for mode, s in summary.items():
        lines.append(f"## mode: {mode}\n")
        lines.append("| difficulty | n | solve | trunc | p50 | p75 | p90 | p95 | rec. cap |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        rows = [("all", s["all"])] + list(s["by_difficulty"].items())
        for name, g in rows:
            flag = " (censored!)" if g["censored_warning"] else ""
            lines.append(
                f"| {name} | {g['n']} | {g['solve_rate']:.2f} | {g['truncation_rate']:.2f}{flag} "
                f"| {g['p50']:.0f} | {g['p75']:.0f} | {g['p90']:.0f} | {g['p95']:.0f} "
                f"| {g['recommended_cap']} |"
            )
        lines.append("\nCap sweep (all difficulties): finished / solved")
        lines.append("| cap | finished | solved |")
        lines.append("|---|---|---|")
        for cap, v in s["all"]["caps"].items():
            lines.append(f"| {cap} | {v['finished']:.2f} | {v['solved']:.2f} |")
        lines.append("")
    return "\n".join(lines)
