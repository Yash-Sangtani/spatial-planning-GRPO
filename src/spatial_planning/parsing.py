"""Extract a plan from raw model output.

The model may write a <think>...</think> block first. We only read text after
the last </think>. If a <think> block never closes, the output was cut off,
and we return None.
"""

from __future__ import annotations

import re

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)


def extract_answer(text: str) -> str | None:
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        return None
    found = _ANSWER_RE.findall(text)
    return found[-1] if found else None


def parse_moves(answer: str | None) -> list[str] | None:
    """Accept only U/D/L/R separated by spaces or commas. Anything else is a format error."""
    if answer is None:
        return None
    s = re.sub(r"[\s,]+", "", answer.upper())
    if not re.fullmatch(r"[UDLR]*", s):
        return None
    return list(s)
