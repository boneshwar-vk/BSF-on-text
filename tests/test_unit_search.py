"""Top-k tracker, class-token lookup, selectivity and the circle test on planted data (CPU)."""
import math

import numpy as np
import pytest
import torch

from bsf_text.bsf import BSFCodec, build_bsf
from bsf_text.featurizers import BSFFeaturizer, RawFeaturizer
from bsf_text.unit_search import (MONTHS, TEMPLATES, WEEKDAYS, TopK, circular_order,
                                  class_token_ids, greedy_cover, known_answer, partial_recon,
                                  project_2d, render_context, selectivity, template_examples)

D = 16


def test_topk_tracker():
    torch.manual_seed(0)
    vals = torch.rand(50, 6)
    tk = TopK(6, 4)
    tk.update(vals[:3], 0)                                       # a chunk smaller than k
    tk.update(vals[3:30], 3)
    tk.update(vals[30:], torch.arange(30, 50))                   # positions given per row
    v, i = vals.sort(dim=0, descending=True)
    assert torch.equal(tk.val, v[:4]) and torch.equal(tk.pos, i[:4])
    off = TopK(6, 2)
    off.update(vals, 1000)
    assert torch.equal(off.pos, i[:2] + 1000)                    # positions are global
    few = TopK(6, 4)
    few.update(vals[:2], 0)
    assert (few.pos[2:] == -1).all() and torch.isinf(few.val[2:]).all()


class _WordTok:
    """Word-level fake: ' word' and 'word' are different single tokens; names in MULTI
    are split in two."""
    bos_token_id = 1
    MULTI = {"Wednesday", "September"}

    def __init__(self):
        self.vocab, self.words = {}, {}

    def _id(self, w):
        if w not in self.vocab:
            self.vocab[w] = len(self.vocab) + 5
            self.words[self.vocab[w]] = w
        return self.vocab[w]

    def __call__(self, text, add_special_tokens=False):
        ids = []
        for j, w in enumerate(text.replace(".", " .").split(" ")):
            if w == "":
                continue
            lead = "_" if (j > 0 or text.startswith(" ")) else ""
            parts = [w[:3], w[3:]] if w in self.MULTI else [w]
            ids += [self._id((lead if k == 0 else "") + p) for k, p in enumerate(parts)]
        return {"input_ids": ids}

    def decode(self, ids):
        return "".join(self.words[int(i)].replace("_", " ") for i in ids)


def test_class_token_ids():
    tok = _WordTok()
    m = class_token_ids(tok, WEEKDAYS)
    assert sorted(set(m.values())) == [0, 1, 3, 4, 5, 6]         # Wednesday is two tokens: dropped
    assert len(m) == 12                                          # both spellings of the other six
    assert m[tok(" Monday")["input_ids"][0]] == 0 and m[tok("Monday")["input_ids"][0]] == 0
    assert tok(" Monday")["input_ids"] != tok("Monday")["input_ids"]
    ex = template_examples(tok, WEEKDAYS, TEMPLATES["weekday"])
    assert len(ex) == 6 * len(TEMPLATES["weekday"]) and {e["cls"] for e in ex} == {0, 1, 3, 4, 5, 6}
    for e in ex:
        assert e["ids"][0] == tok.bos_token_id and m[int(e["ids"][e["pos"]])] == e["cls"]
    assert len(template_examples(tok, MONTHS, TEMPLATES["month"])) == 11 * len(TEMPLATES["month"])
    e = ex[0]
    text = render_context(tok, e["ids"][1:], e["pos"] - 1, width=3)
    assert "[[ Monday]]" in text and text.endswith(".")
    flat = torch.cat([e["ids"][1:6], e["ids"][1:6]])
    assert render_context(tok, flat, 5, width=3, ctx=5).startswith("[[")   # stays inside its row


def test_selectivity_planted_unit():
    n_units, C = 6, 7
    n_class = torch.full((C,), 10)
    fire_class = torch.zeros(n_units, C)
    fire_total = torch.zeros(n_units)
    fire_class[2] = 10                                           # fires on every weekday token
    fire_total[2] = 70                                           # ... and nowhere else
    fire_class[4, 0] = 10                                        # a Monday-only unit
    fire_total[4] = 10
    fire_class[1] = 10                                           # fires everywhere
    fire_total[1] = 7000
    s = selectivity(fire_class, fire_total, n_class)
    assert int(s["f1"].argmax()) == 2
    assert s["precision"][2] == 1.0 and s["recall"][2] == 1.0 and s["n_classes_covered"][2] == 7
    assert s["precision"][4] == 1.0 and s["recall"][4] == pytest.approx(1 / 7)
    assert s["n_classes_covered"][4] == 1
    assert s["precision"][1] == pytest.approx(0.01) and s["recall"][1] == 1.0
    assert s["f1"][0] == 0 and s["precision"][0] == 0


def _circle(C, r=1.0, phase=0.3):
    a = phase + 2 * math.pi * np.arange(C) / C
    return np.stack([r * np.cos(a), r * np.sin(a)], 1)


def test_circular_order_detects_circle():
    r = circular_order(_circle(7), n_perm=10000, seed=0)
    assert r["adjacent_correct"] == 7 and r["is_cyclic"] and 0 < r["perm_p"] < 0.01
    assert circular_order(_circle(12), n_perm=50)["perm_p"] == pytest.approx(1 / 51)   # never 0
    assert r["radius_cv"] == pytest.approx(0.0, abs=1e-9)
    assert circular_order(_circle(7)[::-1].copy())["is_cyclic"]        # direction does not matter
    assert circular_order(_circle(7) + 5.0)["is_cyclic"]                # nor does an offset
    shuffled = _circle(7)[[0, 3, 6, 2, 5, 1, 4]]                        # step 3 around the circle
    s = circular_order(shuffled, n_perm=2000)
    assert s["adjacent_correct"] == 0 and not s["is_cyclic"] and s["perm_p"] == 1.0
    one_swap = _circle(7)[[1, 0, 2, 3, 4, 5, 6]]
    assert circular_order(one_swap, n_perm=2000)["adjacent_correct"] == 5
    assert circular_order(_circle(12), n_perm=2000)["perm_p"] < 0.01


def _planted(C=7, n_per=40, noise=0.05, seed=0):
    g = torch.Generator().manual_seed(seed)
    plane = torch.linalg.qr(torch.randn(D, 2, generator=g))[0].t()     # [2, d]
    labels = torch.arange(C).repeat_interleave(n_per)
    pts = torch.tensor(_circle(C), dtype=torch.float32)[labels] @ plane * 3
    return pts + noise * torch.randn(len(pts), D, generator=g), labels, plane


def test_project_2d_recovers_planted_plane():
    X, labels, plane = _planted()
    xy, cent, var = project_2d(X.numpy(), labels.numpy(), 7)
    assert var > 0.95 and xy.shape == (280, 2) and cent.shape == (7, 2)
    assert circular_order(cent)["is_cyclic"]
    assert np.allclose(np.linalg.norm(cent, axis=1), 3.0, atol=0.1)
    _, cent2, _ = project_2d(X[labels != 3].numpy(), labels[labels != 3].numpy(), 7)
    assert np.isnan(cent2[3]).all() and np.isfinite(cent2[[0, 6]]).all()


def _bsf(G=6, S=2, l0=2, seed=0):
    torch.manual_seed(seed)
    model, _ = build_bsf("vanilla", D, G, S, l0)
    return model


def test_partial_recon_single_block():
    f = BSFFeaturizer(BSFCodec(_bsf(), torch.randn(D), 0.8, "vanilla", device="cpu"))
    z = f.encode(torch.randn(9, D) * 3)
    one = partial_recon(f, z, [4])
    assert torch.allclose(one, z[:, 4] @ f.W_units[4], atol=1e-6)
    every = partial_recon(f, z, list(range(6)))
    assert torch.allclose(every + f.bias, f.decode(z), atol=1e-5)       # all units + bias = decode


def test_greedy_cover():
    fire = torch.zeros(10, 4, dtype=torch.bool)
    fire[:6, 0] = True                                           # 60%
    fire[4:9, 1] = True                                          # adds 3 -> 90%
    fire[9, 2] = True                                            # adds 1 -> 100%
    assert greedy_cover(fire, 0.5) == 1 and greedy_cover(fire, 0.9) == 2
    assert greedy_cover(fire, 1.0) == 3
    assert greedy_cover(fire[:, :2], 1.0) is None                # cannot be reached
    assert greedy_cover(torch.zeros(0, 3, dtype=torch.bool)) is None


def test_known_answer_finds_planted_circle_block():
    """A BSF whose block 3 spans the weekday plane and fires on class tokens only."""
    X, labels, plane = _planted(n_per=40)
    model = _bsf(G=6, S=2, l0=1)
    with torch.no_grad():
        model.W_dec[6:8] = plane                                 # block 3 = the planted plane
        model.W_enc[:, 6:8] = plane.t() * 4                      # and it wins the TopK there
    f = BSFFeaturizer(BSFCodec(model, torch.zeros(D), 1.0, "vanilla", device="cpu"), "planted")
    g = torch.Generator().manual_seed(1)
    bg = torch.randn(2000, D, generator=g)
    bg = bg - (bg @ plane.t()) @ plane                           # background: nothing in the plane
    fire_total = (f.encode(torch.cat([bg, X])).norm(dim=-1) > 0).sum(0)
    r = known_answer(f, X, labels, 7, fire_total, chunk=64, n_perm=2000)
    assert r["top_units"][0]["unit"] == 3 and r["selected_units"] == [3]
    assert r["top_units"][0]["precision"] == 1.0 and r["top_units"][0]["recall"] == 1.0
    assert r["top_units"][0]["n_classes_covered"] == 7 and r["n_selective_units"] == 1
    assert r["cover90_units"] == 1 and r["per_class_counts"] == [40] * 7
    assert r["circ"]["is_cyclic"] and r["circ"]["var_top2"] > 0.95 and r["circ"]["perm_p"] < 0.01
    assert r["pr_out_selected"] == pytest.approx(2.0, abs=0.1)
    # "best 3" holds only blocks that fire on a class token at all: here just the planted one
    assert r["selected_units_top3"] == [3] and r["_points"]["xy"].shape == (280, 2)
    assert r["circ_top3"]["is_cyclic"] and r["n_tokens_written"] == 280
    # raw: all dimensions, same circle
    raw = known_answer(RawFeaturizer(D), X, labels, 7, n_perm=2000)
    assert raw["selected_units"] == "all" and raw["circ"]["is_cyclic"] and raw["circ"]["var_top2"] > 0.95
    # a class with no tokens: reported, no circle statistics
    keep = labels != 2
    miss = known_answer(RawFeaturizer(D), X[keep], labels[keep], 7)
    assert miss["circ"] == {"missing_classes": [2]} and miss["per_class_counts"][2] == 0
    with pytest.raises(ValueError):
        known_answer(f, X, labels, 7)


def test_known_answer_matched_subspace_for_s1():
    """Equal subspace size: an S=1 featurizer reports its best 2 units (and best 6) when the
    run also has a block featurizer of size 2. Here two units span the planted plane."""
    X, labels, plane = _planted(n_per=40)
    torch.manual_seed(0)
    model, _ = build_bsf("vanilla", D, 12, 1, 2)
    with torch.no_grad():
        model.W_dec[3], model.W_dec[8] = plane[0], plane[1]      # units 3 and 8 = the plane's axes
        model.W_enc[:, 3], model.W_enc[:, 8] = plane[0] * 4, plane[1] * 4
    f = BSFFeaturizer(BSFCodec(model, torch.zeros(D), 1.0, "vanilla", device="cpu"), "s1")
    g = torch.Generator().manual_seed(1)
    bg = torch.randn(2000, D, generator=g)
    bg = bg - (bg @ plane.t()) @ plane
    fire_total = (f.encode(torch.cat([bg, X])).norm(dim=-1) > 0).sum(0)
    r = known_answer(f, X, labels, 7, fire_total, chunk=64, n_perm=2000, match_sizes=(2, 2, 1))
    assert set(r["matched"]) == {"S2", "S2x3"}                    # sizes > 1, once each
    m2 = r["matched"]["S2"]
    assert sorted(m2["selected_units"]) == [3, 8] and m2["n_tokens_written"] == 280
    assert m2["circ"]["is_cyclic"] and m2["circ"]["var_top2"] > 0.95
    assert m2["pr_out_selected"] == pytest.approx(2.0, abs=0.1)
    assert {3, 8} <= set(r["matched"]["S2x3"]["selected_units"]) and len(r["matched"]["S2x3"]["selected_units"]) <= 6
    assert sorted(r["selected_units"]) == [3, 8]                  # the default rule: every selective unit
    assert "matched" not in known_answer(f, X, labels, 7, fire_total, chunk=64, n_perm=200)
    # a block featurizer never gets "matched": it is the reference
    blk = BSFFeaturizer(BSFCodec(_bsf(G=6, S=2, l0=1), torch.zeros(D), 1.0, "vanilla", device="cpu"))
    ft = (blk.encode(torch.cat([bg, X])).norm(dim=-1) > 0).sum(0)
    assert "matched" not in known_answer(blk, X, labels, 7, ft, n_perm=200, match_sizes=(2,))


def test_collinear_centroids_get_no_circle_score():
    """The output of ONE scalar unit lies on a line. There the angular order is rounding
    noise, and the permutation p-value is anti-conservative (0.115 at the 0.05 level for 12
    classes, by simulation), so no score is given. A real circle keeps its score."""
    from bsf_text.unit_search import _circ
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(12), 4)
    for _ in range(50):
        line = (rng.normal(size=(12, 1)) * rng.normal(size=(1, D)))[labels]      # rank 1
        r = _circ(line, labels, 12, 200, 0)
        assert r["collinear"] is True and "perm_p" not in r and "adjacent_correct" not in r
        assert r["var_pc2"] <= 1e-10 and r["var_top2"] == pytest.approx(1.0)
    X, lab, _ = _planted(C=12, n_per=4, noise=0.0)
    ok = _circ(X.double().numpy(), lab.numpy(), 12, 2000, 0)
    assert "collinear" not in ok and ok["is_cyclic"] and ok["var_pc2"] == pytest.approx(0.5, abs=1e-6)
    # a single S=1 unit through known_answer: units 3 only, the plane's first axis
    X, labels7, plane = _planted(n_per=40)
    torch.manual_seed(0)
    model, _ = build_bsf("vanilla", D, 12, 1, 1)
    with torch.no_grad():
        model.W_dec[3] = plane[0]
        model.W_enc[:, 3] = plane[0] * 50
    f = BSFFeaturizer(BSFCodec(model, torch.zeros(D), 1.0, "vanilla", device="cpu"), "one")
    ft = (f.encode(X).norm(dim=-1) > 0).sum(0)
    r = known_answer(f, X, labels7, 7, ft, chunk=64, n_perm=200)
    assert r["selected_units"] == [3] and r["n_tokens_written"] == 280
    assert r["circ"]["collinear"] is True and "perm_p" not in r["circ"]
    assert r["pr_out_selected"] == pytest.approx(1.0)
