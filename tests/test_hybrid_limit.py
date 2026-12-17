"""
Uji unit Tahap B (mode hibrid) tanpa Gemini API.
Menjalankan:  python -m pytest -q tests/test_hybrid_limit.py
"""
import json
import warnings

import pytest

from topicmind.llm_engine import LLMExtractionEngine, OTHERS_NAME

W = 0.577  # bobot sumbu pribadi: kemiripan dalam keluarga = 1/(1+W^2) ~ 0,75


class FakeEngine(LLMExtractionEngine):
    """Mesin tanpa jaringan: vektor ditentukan nama tema 'F<keluarga>_<no>'."""

    def __init__(self, **kw):
        kw.setdefault("api_key", None)
        super().__init__(**kw)
        self.client = None
        self.prompts = []

    def embed_content(self, texts):
        fams, vecs = {}, []
        names = [t.split(".")[0] for t in texts]
        for n in names:
            fams.setdefault(n.split("_")[0], len(fams))
        nf = 12
        for k, n in enumerate(names):
            v = [0.0] * (nf + len(names))
            v[fams[n.split("_")[0]]] = 1.0
            v[nf + k] = W
            vecs.append(self._normalize(v))
        return vecs


def theme(name, ids):
    return {"theme_name": name, "description": "d", "subthemes": [name + "-s"],
            "associated_response_ids": list(ids)}


def run(engine, themes_per_batch, n):
    return engine.merge_themes(themes_per_batch, expected_ids=range(n))


def by_name(res):
    return {t["theme_name"]: t for t in res}


def test_unassigned_responses_go_to_lainnya():
    e = FakeEngine(min_support=None, max_themes=None, merge_floor=None)
    res = run(e, [[theme("Fa_1", [0, 1, 2]), theme("Fb_1", [3, 4])]], 10)
    lain = by_name(res)[OTHERS_NAME]
    assert sorted(lain["associated_response_ids"]) == [5, 6, 7, 8, 9]
    assert res[-1]["theme_name"] == OTHERS_NAME
    assert e.report["n_unassigned_by_llm"] == 5
    assert e.report["coverage_llm_pct"] == 50.0
    covered = set()
    for t in res:
        covered |= set(t["associated_response_ids"])
    assert covered == set(range(10))


def test_llm_lainnya_not_merged_semantically_and_counts_as_covered():
    e = FakeEngine(min_support=None, max_themes=None, merge_floor=None)
    res = run(e, [[theme("Fa_1", [0, 1]), theme("Lainnya", [2, 3])]], 4)
    assert len(res) == 2 and res[-1]["theme_name"] == OTHERS_NAME
    assert sorted(res[-1]["associated_response_ids"]) == [2, 3]
    assert e.report["n_unassigned_by_llm"] == 0
    assert e.report["coverage_llm_pct"] == 100.0


def test_min_support_moves_small_theme_not_drops():
    e = FakeEngine(min_support=2, max_themes=None, merge_floor=None)
    res = run(e, [[theme("Fa_1", [0, 1, 2]), theme("Fb_1", [3])]], 4)
    names = by_name(res)
    assert "Fb_1" not in names
    assert names[OTHERS_NAME]["associated_response_ids"] == [3]
    assert "Fb_1" in names[OTHERS_NAME]["subthemes"]


def test_cap_merges_down_and_keeps_subthemes():
    themes = [theme(f"F{c}_1", range(i * 3, i * 3 + 3)) for i, c in enumerate("abcdefghij")]
    e = FakeEngine(min_support=None, max_themes=5, merge_floor=None)
    res = run(e, [themes], 30)
    assert len(res) == 5 and e.report["n_merges_by_cap"] == 5
    covered = set()
    for t in res:
        covered |= set(t["associated_response_ids"])
    assert covered == set(range(30))
    assert any(len(t["subthemes"]) > 1 for t in res)


def test_auto_floor_merges_only_similar_pairs():
    # 3 keluarga, masing-masing 2 tema serumpun (sim ~0,75 < theta 0,80 tetapi >= 0,70)
    ths = []
    k = 0
    for fam in "abc":
        for no in (1, 2):
            ths.append(theme(f"F{fam}_{no}", range(k, k + 3)))
            k += 3
    e = FakeEngine(min_support=None, max_themes=20, merge_floor=0.70, min_themes=3)
    res = run(e, [ths], 18)
    assert len(res) == 3 and e.report["n_merges_by_floor"] == 3
    assert e.report["n_merges_by_cap"] == 0
    # floor lebih tinggi daripada kemiripan -> tidak ada penggabungan
    e2 = FakeEngine(min_support=None, max_themes=20, merge_floor=0.90, min_themes=3)
    assert len(run(e2, [ths], 18)) == 6


def test_min_themes_stops_floor_merging():
    ths = []
    k = 0
    for fam in "abc":
        for no in (1, 2):
            ths.append(theme(f"F{fam}_{no}", range(k, k + 3)))
            k += 3
    e = FakeEngine(min_support=None, max_themes=20, merge_floor=0.70, min_themes=5)
    res = run(e, [ths], 18)
    assert len(res) == 5


def test_target_mode_exact_count_with_lainnya():
    themes = [theme(f"F{c}_1", range(i * 3, i * 3 + 3)) for i, c in enumerate("abcdefghij")]
    e = FakeEngine(min_support=None, target_themes=6)
    res = run(e, [themes], 33)  # 3 respons tanpa tema -> Lainnya
    assert len(res) == 6 and res[-1]["theme_name"] == OTHERS_NAME
    assert e.report["mode"] == "target" and e.report["n_themes_final"] == 6


def test_target_larger_than_supported_warns_no_split():
    e = FakeEngine(min_support=None, target_themes=8)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = run(e, [[theme("Fa_1", [0, 1]), theme("Fb_1", [2, 3])]], 4)
    assert len(res) == 2
    assert e.warnings and any("target" in str(x.message) for x in w)


def test_validation_ranges():
    for kw in ({"target_themes": 2}, {"target_themes": 21}, {"max_themes": 21},
               {"min_themes": 2}, {"min_themes": 10, "max_themes": 5},
               {"merge_floor": 1.5}):
        with pytest.raises(ValueError):
            FakeEngine(**kw)


def test_prompt_contains_rules_and_range():
    e = FakeEngine()
    p = e.build_prompt(["a", "b"], [0, 1])
    assert "WAJIB dikaitkan ke minimal satu tema" in p and OTHERS_NAME in p
    assert "antara 3 hingga 9" in p
    e2 = FakeEngine(target_themes=7)
    assert "antara 7 hingga 10" in e2.build_prompt(["a"], [0])


def test_extract_themes_end_to_end_with_mock_llm():
    class E(FakeEngine):
        def call_api(self, prompt):
            return json.dumps({"themes": [
                {"theme_id": "T1", "theme_name": "Fa_1", "description": "d",
                 "subthemes": ["x"], "associated_response_ids": [0, 1, 2]},
            ]})
    e = E(batch_size=5, min_support=None, max_themes=9)
    out = e.extract_themes([f"r{i}" for i in range(8)])
    names = [t["theme_name"] for t in out["themes"]]
    assert names[-1] == OTHERS_NAME
    assert e.report["n_responses"] == 8 and e.report["n_in_lainnya"] == 5


# ---------------------------------------------------------------- cache / determinisme
class _Resp:
    def __init__(self, text):
        self.text = text


class _Emb:
    def __init__(self, values):
        self.values = values


class _EmbResult:
    def __init__(self, vecs):
        self.embeddings = [_Emb(v) for v in vecs]


class FlakyClient:
    """Klien tiruan non-deterministik: setiap panggilan memberi jawaban berbeda."""

    def __init__(self):
        self.n_llm = 0
        self.n_emb = 0
        outer = self

        class Models:
            def generate_content(self, model, contents, config):
                outer.n_llm += 1
                k = outer.n_llm
                return _Resp(json.dumps({"themes": [
                    {"theme_id": "T1", "theme_name": f"Tema variasi {k}",
                     "description": "d", "subthemes": ["s"],
                     "associated_response_ids": [0, 1, 2]}]}))

            def embed_content(self, model, contents):
                outer.n_emb += 1
                return _EmbResult([[1.0 + outer.n_emb, float(i)] for i, _ in enumerate(contents)])

        self.models = Models()


def _engine(tmp_path, client):
    e = LLMExtractionEngine(api_key="x", batch_size=50, min_support=None, cache_dir=str(tmp_path))
    e.client = client
    return e


def test_cache_makes_reruns_identical_and_skips_api(tmp_path):
    pytest.importorskip("google.genai")
    texts = [f"respons {i}" for i in range(6)]
    c1 = FlakyClient()
    out1 = _engine(tmp_path, c1).extract_themes(texts)
    assert c1.n_llm == 1

    c2 = FlakyClient()  # sesi baru, klien baru yang akan memberi jawaban berbeda
    e2 = _engine(tmp_path, c2)
    out2 = e2.extract_themes(texts)
    assert out2 == out1
    assert c2.n_llm == 0 and c2.n_emb == 0 and e2.cache_hits >= 1


def test_without_cache_flaky_llm_differs(tmp_path):
    pytest.importorskip("google.genai")
    texts = [f"respons {i}" for i in range(6)]
    e1 = LLMExtractionEngine(api_key="x", min_support=None)
    e1.client = FlakyClient()
    e2 = LLMExtractionEngine(api_key="x", min_support=None)
    e2.client = FlakyClient()
    e2.client.n_llm = 5
    assert e1.extract_themes(texts) != e2.extract_themes(texts)


def test_cache_key_changes_with_parameters(tmp_path):
    pytest.importorskip("google.genai")
    texts = [f"respons {i}" for i in range(6)]
    c1 = FlakyClient()
    _engine(tmp_path, c1).extract_themes(texts)
    c2 = FlakyClient()
    e2 = LLMExtractionEngine(api_key="x", min_support=None, seed=7, cache_dir=str(tmp_path))
    e2.client = c2
    e2.extract_themes(texts)
    assert c2.n_llm == 1  # seed beda -> cache tidak dipakai
