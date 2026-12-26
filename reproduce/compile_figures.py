"""Compile the figures filled by reproduce/make_figures.py into PDF files (needs pdflatex with TikZ and pgfplots).

Usage: python reproduce/compile_figures.py
Writes reproduce/output/figures/pdf/<figure>.pdf, one standalone page per figure, with the paper's styles
(figures/tex/preamble.tex). Exits 1 if any figure does not compile.

Each pdflatex run is stopped after COMPILE_TIMEOUT seconds (default 300) and reads no input, so a TeX installation
that waits for a prompt (for example MiKTeX asking to install a package) fails instead of hanging. SKIP_FIGURES=1
skips the step. With MiKTeX, allow missing packages to be installed automatically, or install TikZ and pgfplots first.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "reproduce" / "output" / "figures"
OUT = SRC / "pdf"
TIMEOUT = int(os.environ.get("COMPILE_TIMEOUT", "300"))


def main() -> int:
    if os.environ.get("SKIP_FIGURES") == "1":
        print("[compile_figures] skipped (SKIP_FIGURES=1)")
        return 0
    if not shutil.which("pdflatex"):
        raise SystemExit("pdflatex not found")
    figs = sorted(f for f in SRC.glob("*.tex"))
    if not figs:
        raise SystemExit("no filled figures: run python reproduce/make_figures.py first")
    OUT.mkdir(parents=True, exist_ok=True)
    pre = Path(os.path.relpath(REPO / "figures" / "tex" / "preamble.tex", OUT)).as_posix()   # relative: paths may hold spaces
    bad = []
    for f in figs:
        doc = OUT / f"{f.stem}.tex"
        doc.write_text("\\documentclass[11pt,border=1pt]{standalone}\n\\input{" + pre + "}\n\\begin{document}\n"
                       "\\input{../" + f.name + "}\n\\end{document}\n", encoding="utf-8")
        try:
            r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", doc.name], cwd=OUT,
                               capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=TIMEOUT)
            ok, why = r.returncode == 0 and (OUT / f"{f.stem}.pdf").exists(), f"see {f.stem}.log"
        except subprocess.TimeoutExpired:
            ok, why = False, f"stopped after {TIMEOUT} s"
        print(f"  {f.stem:28s} {'ok' if ok else 'FAILED (' + why + ')'}")
        if not ok:
            bad.append(f.stem)
    print(f"[compile_figures] {len(figs) - len(bad)} of {len(figs)} figures compiled -> reproduce/output/figures/pdf/")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
