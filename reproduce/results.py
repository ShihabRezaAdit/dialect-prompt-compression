"""Where the reproduction scripts read and write.

load(rel) reads a result file named as the study's analysis steps write it ("<analysis>/results/<file>.json") from
results/summary/<analysis>/<file>.json.
"""
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SUMMARY = REPO / "results" / "summary"
OUT = REPO / "reproduce" / "output"
EXPECTED = REPO / "reproduce" / "expected"
FOLDERS = {'Robustness/further_analyses/results': 'further_analyses', 'Robustness/heldout/results': 'heldout', 'Robustness/heldout_rates/results': 'heldout_rates', 'Robustness/indian_english_answers/results': 'indian_english_answers', 'Robustness/length_matched_controls/results': 'length_matched_controls', 'Robustness/saved_output_checks/results': 'saved_output_checks', 'Robustness/selective_context_mechanism/results': 'selective_context_mechanism', 'SETUP/results': 'setup_check', 'indian_english/results': 'indian_english', 'long_input/results': 'long_input', 'mechanism/results': 'mechanism', 'passage_only/results': 'passage_only', 'passage_only_survival/results': 'passage_only_answer_survival', 'passage_only_vsR/results': 'passage_only_vs_random', 'protection/results': 'protection', 'question_aware/results': 'question_aware', 'random_protection/results': 'random_protection', 'redial/results': 'redial', 'redial_rendered/results': 'redial_rendered', 'rendered_vs_natural/results': 'rendered_vs_natural', 'rendered_vs_natural_scorer_analysis/results': 'rendered_vs_natural_scorer_analysis', 'rendering_audit/results': 'rendering_audit', 'rendering_audit_agreement_v2': 'rendering_audit_agreement', 'retention/results': 'retention', 'scale_precision/results': 'scale_precision', 'window_tail/results': 'window_tail'}


def path(rel: str) -> Path:
    for key in sorted(FOLDERS, key=len, reverse=True):
        if rel.startswith(key + "/"):
            return SUMMARY / FOLDERS[key] / rel[len(key) + 1:].replace("_v2", "")
    raise SystemExit(f"no result folder for {rel}")


def load(rel: str):
    return json.loads(path(rel).read_text(encoding="utf-8"))


def replace_block(text: str, name: str, body: str) -> str:
    """Rewrite the lines between '% >>> GENERATED <name> ...' and '% <<< END GENERATED <name>'."""
    rx = re.compile(r"(% >>> GENERATED " + re.escape(name) + r"\b[^\n]*\n)(.*?)(% <<< END GENERATED " + re.escape(name) + r"\b)", re.S)
    if not rx.search(text):
        raise SystemExit(f"no GENERATED {name} block")
    return rx.sub(lambda m: m.group(1) + body.rstrip("\n") + "\n" + m.group(3), text, count=1)
