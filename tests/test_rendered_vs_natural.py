"""rendered_vs_natural (exploratory): matched-feature typing, rendering jobs, and the rendered-versus-natural analysis
on the synthetic study."""
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import fake_study  # noqa: E402
from dialect_compression import config as C  # noqa: E402
from dialect_compression import study as E  # noqa: E402
from dialect_compression import survival as sv  # noqa: E402
from dialect_compression import rendered_vs_natural  # noqa: E402


def _types(sae, aae):
    s, d = sv.tokens(sae), sv.tokens(aae)
    return [rendered_vs_natural.matched_type(s[o.i1:o.i2], d[o.j1:o.j2]) for o in sv.diff_ops(s, d) if o.tag == "replace"]


def test_matched_types_same_rule_everywhere():
    assert _types("he is not here", "he ain't here") == ["aint"]
    assert _types("he is not here", "he ain’t here") == ["aint"]          # curly apostrophe
    assert _types("she is always working", "she be working") == ["invariant_be"]
    assert _types("they have finished", "they done finished") == ["completive_done"]
    assert _types("we were late", "we was late") == ["was_for_were"]
    assert _types("he doesn't care", "he don't care") == ["dont_for_doesnt"]
    assert _types("she walks home", "she walk home") == ["verb_s_absence"]
    assert _types("the car is red", "the whip is red") == [None]
    s, d = sv.tokens("he is tall"), sv.tokens("he tall")
    assert rendered_vs_natural.zero_copula_ops(s, d) == 1


def test_render_jobs_seeds_disjoint_from_rendering_audit():
    with tempfile.TemporaryDirectory() as t:
        cfg = fake_study.make(t)
        st = E.Study(cfg)
        jobs = rendered_vs_natural.build_render_jobs(st.items(), cfg)
        assert len(jobs) == len(st.items()["tweets"]) and all(j["kind"] == "tweet" for j in jobs)
        rendering_audit = {j["k"] for j in E.build_render_jobs(st.items(), cfg)}
        assert not rendering_audit & {j["k"] for j in jobs}
        assert all(j["k"] >= cfg["rendered_vs_natural"]["k_offset"] for j in jobs)


def test_rendered_vs_natural_analysis_end_to_end():
    with tempfile.TemporaryDirectory() as t:
        cfg = fake_study.make(t)
        fake_study.run_all(cfg)
        fake_study.make_rendered_vs_natural(cfg)
        st = E.Study(cfg)
        res = rendered_vs_natural.analyze(st)
        cell = res["cells"]["L1|0.5"]
        assert cell["n"] > 0 and "rendered_minus_natural" in cell
        mf = res["matched_features"]
        assert "was_for_were" in mf["types"] or "aint" in mf["types"]
        assert set(mf["zero_copula_deletions"]) == {"squad_rendered", "tweets_natural", "tweets_rendered"}
        assert st.p("rendered_vs_natural", "report", "rendered_vs_natural_report.md").exists()
