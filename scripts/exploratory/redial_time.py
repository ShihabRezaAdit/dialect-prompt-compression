"""ReDial's official grader for the integrated-reasoning task ("comprehensive", AsyncHow): the last <answer> text,
read as a duration and compared with the gold range.

Ported from utils/utils.py of https://github.com/fangru-lin/redial_dialect_robustness_fairness (commit
0613717d59c0e3e72886231102e7eaeea964225d): find_answer_comprehensive, text_to_number_updated, measure_perf,
check_correctness_comprehensive. Same regular expressions, unit table and rules, with their quirks (for example "2 hrs"
is not read). Changes: the duration is also returned for wrong answers (needed for flips); the gold range is parsed
without eval; the original's unreachable fallback branch is left out.

The original is under this licence:

MIT License

Copyright (c) 2024 fangru.lin

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
import ast
import re
from datetime import timedelta

TEXT_NUM = {"an", "one", "two", "three", "four", "five", "a", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
            "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty",
            "fifty", "sixty", "seventy", "eighty", "ninety", "hundred", "thousand", "million", "half"}
NUM_WORDS = {"an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "a": 1, "six": 6, "seven": 7, "eight": 8, "nine": 9,
             "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
             "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
             "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000, "million": 1000000}
SPAN = re.compile(r"\b\d+(?:,\d{3})*(?:\.\d+)?\s*(?:min|minute|minutes|hr|hour|hours|sec|second|seconds|week|weeks|day|days|"
                  r"month|months|year|years|s|h|m|d|w)")


def find_answer(output: str) -> str:
    """The text in the last <answer></answer>, lower-cased; '' without tags (wrong)."""
    f = re.findall(r"<answer>(.*?)</answer>", output or "", re.DOTALL)
    return f[-1].strip().lower() if f else ""


def _word_number(s: str) -> int:
    parts = s.split()
    if "and" in parts:
        parts.remove("and")
    total = current = 0
    for part in parts:
        if part in NUM_WORDS:
            scale = NUM_WORDS[part]
            if scale > 100:
                total, current = total + current * scale, 0
            elif scale == 100:
                current *= scale
            else:
                current += scale
        else:
            current += sum(NUM_WORDS.get(n, 0) for n in part.split("-"))
    return total + current


def _words_to_numbers(s: str) -> str:
    for m in re.findall(r"\b(?:[a-zA-Z]+(?:-)?)+\b", s):
        n = _word_number(m)
        if n > 0:
            s = s.replace(m, str(n), 1)
    return s


def duration(response: str) -> tuple | None:
    """(shortest, longest) duration read from an answer, or None if the official grader cannot read one."""
    if not response:
        return None
    a = response.lower()
    f = re.findall(r"\b\w+ and a half", a)
    if f:
        prec = re.findall(r"\b\w+", f[0])[0]
        if prec not in TEXT_NUM:
            a = a.replace(f[0], f"and half {prec}")
        a = _words_to_numbers(a.replace("half a ", "0.5")).replace(" and half", ".5")
    if "=" in a:
        a = a.split("=")[-1]
    if " or " in a:
        a = a.split(" or ")[-1]
    if "(" in a:
        a = a.split("(")[0]
    if " to " in a:
        return None
    lo = hi = timedelta()
    spans = SPAN.findall(a)
    try:
        for s in spans:
            t = float(re.findall(r"\b\d+(?:,\d{3})*(?:\.\d+)?", s)[-1].replace(",", ""))
            u = re.findall(r"\b[a-z]+", s)[-1].strip()
            if u in ("year", "years", "y"):
                d = (timedelta(days=t * 365), timedelta(days=t * 366))
            elif u in ("month", "months", "m"):
                d = (timedelta(days=t * 28), timedelta(days=t * 31))
            elif u in ("week", "weeks", "w"):
                d = (timedelta(weeks=t),) * 2
            elif u in ("day", "days", "d"):
                d = (timedelta(days=t),) * 2
            elif u in ("hour", "hours", "h"):
                d = (timedelta(hours=t),) * 2
            elif u in ("minute", "min", "minutes", "mins"):
                d = (timedelta(minutes=t),) * 2
            elif u in ("second", "sec", "seconds", "secs"):
                d = (timedelta(seconds=t),) * 2
            else:
                return None
            lo, hi = lo + d[0], hi + d[1]
    except (IndexError, OverflowError):
        return None
    return (lo, hi) if spans else None


def gold_range(s: str) -> tuple:
    """'[datetime.timedelta(seconds=4800), datetime.timedelta(seconds=4800)]' -> (shortest, longest); stops otherwise."""
    try:
        node = ast.parse(s.strip(), mode="eval").body
        out = []
        for c in node.elts:
            if (c.func.attr if isinstance(c.func, ast.Attribute) else c.func.id) != "timedelta":
                raise ValueError("not a timedelta")
            out.append(timedelta(*[ast.literal_eval(x) for x in c.args], **{k.arg: ast.literal_eval(k.value) for k in c.keywords}))
        lo, hi = out
    except (SyntaxError, AttributeError, TypeError, ValueError) as e:
        raise SystemExit(f"ReDial gold answer is not a pair of durations ({type(e).__name__})")
    if not timedelta() < lo <= hi:
        raise SystemExit("ReDial gold duration is not a positive range")
    return lo, hi


def correct(answer: str, gold: tuple) -> bool:
    d = duration(answer)
    return d is not None and (gold[0] <= d[0] <= gold[1] or gold[0] <= d[1] <= gold[1])


def flip_key(answer: str) -> str | None:
    """Comparable form of an answer: its duration, else its text; None without an answer."""
    d = duration(answer)
    return f"{d[0].total_seconds():g}-{d[1].total_seconds():g}s" if d else (answer or None)
