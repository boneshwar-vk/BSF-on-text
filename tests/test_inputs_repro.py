"""The input checks (scripts/17_check_inputs.py) and the reproduction check
(scripts/18_repro_check.py) on small synthetic inputs: a complete set passes, and each
defect gives its own FAIL line; script 18 names a planted position and label set."""
import json
import pickle
import re
import runpy
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from bsf_text import config as bsf_config
from bsf_text import downstream as dn
from bsf_text.bsf import build_bsf, save_checkpoint, save_manifest, sha256_file
from bsf_text.check_inputs import NEEDS, VARIABLES, run_checks
from bsf_text.config import load_config
from bsf_text.featurizers import parse_spec

ROOT = Path(__file__).resolve().parents[1]
D, NL, LAYERS = 8, 4, [1, 2, 3]
MEASURE = "weighted_heat_t=0.3_kernel_entropy"


def _records(n_q=50, per=5, seed=0):
    """Questions with a most-likely answer (gen -1) and `per` sampled ones. The second
    half of the questions is harder; no question has only wrong or only right samples."""
    rng = np.random.default_rng(seed)
    recs, hard = [], np.where(np.arange(n_q) < n_q // 2, 0.25, 0.7)
    for q in range(n_q):
        wrong = rng.random(per + 1) < hard[q]
        wrong[1], wrong[2] = False, True
        for i, gen in enumerate(range(-1, per)):
            recs.append({"row": len(recs), "qid": f"id{q}", "q_index": q, "gen_index": gen,
                         "question": f"question {q}", "response": "a",
                         "accuracy": 0.0 if wrong[i] else 1.0, "is_most_likely": gen == -1,
                         "n_answer_tokens": int(rng.integers(1, 6))})
    return recs, hard


def _good(root: Path, seed=0) -> dict:
    """A complete set of inputs under `root`; returns {variable: path} plus the config."""
    rng = np.random.default_rng(seed)
    recs, hard = _records(seed=seed)
    wrong = np.array([r["accuracy"] == 0.0 for r in recs])
    kle_out = root / "kle_out"
    kle_out.mkdir(parents=True)
    (kle_out / "records.json").write_text(json.dumps(recs))
    u = rng.normal(size=D)
    for variant, signal in (("last", 2.0), ("mean", 0.6)):          # two positions, two answers
        X = rng.normal(size=(len(recs), NL, D)) + signal * wrong[:, None, None] * u
        np.save(kle_out / f"resid_{variant}.npy", X.astype(np.float16))
    flip = rng.random(len(recs)) < 0.2                                # the re-judged labels differ
    labels = {f"{r['qid']}|{r['gen_index']}": int((r["accuracy"] == 1.0) != f) for r, f in zip(recs, flip)}
    (kle_out / "labels_rejudged.json").write_text(json.dumps({"labels": labels}))
    kle_run = root / "kle_run"
    (kle_run / "files").mkdir(parents=True)
    unc = {"uncertainty_measures": {MEASURE: (hard + 0.2 * rng.normal(size=len(hard))).tolist(),
                                    "semantic_entropy": rng.random(len(hard)).tolist()}}
    with open(kle_run / "files" / "uncertainty_measures.pkl", "wb") as f:
        pickle.dump(unc, f)
    gs = root / "sae_variants.json"
    gs.write_text(json.dumps({str(l): 20 + l for l in LAYERS}))
    entries = {}
    for layer in LAYERS:
        torch.manual_seed(layer)
        model, kw = build_bsf("vanilla", D, 6, 2, 2)
        d = root / "bsf" / "old" / f"layer_{layer:02d}"
        w = save_checkpoint(d, model, "vanilla", kw, torch.zeros(D), 1.0, {"layer": layer})
        entries[layer] = {"dir": str(d), "weights": w.name, "sha256": sha256_file(w)}
    old = root / "manifests" / "old.json"
    save_manifest(old, {"run_name": "old", "variant": "vanilla", "n_groups": 6, "group_size": 2,
                        "l0": 2, "layers": entries})
    vals = {"GS": gs, "OLD": old, "KLE_OUT": kle_out, "KLE_RUN": kle_run}
    for var, stem in (("ID", "id_rows"), ("OOD", "ood_rows")):
        rows = [{"id": f"{stem}{i}", "label": i % 2, "split": "train" if i < 6 else "test"} for i in range(8)]
        vals[var] = root / f"{stem}.jsonl"
        vals[var].write_text("".join(json.dumps(r) + "\n" for r in rows))
        acts = root / "orig" / "artifacts" / "acts" / stem
        acts.mkdir(parents=True)
        for r in rows:
            np.savez(acts / f"{r['id']}.npz", acts=np.zeros((NL, 3, D), np.float16),
                     gen_ids=np.arange(3), gold_ids=np.arange(2))
    conf = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    conf["activations"].update(n_layers=NL, d_model=D)
    conf["bsf"]["device"] = "cpu"
    conf["downstream"]["cv_repeats"] = 3
    (root / "config.yaml").write_text(yaml.safe_dump(conf))
    return {k: str(v) for k, v in vals.items()}


@pytest.fixture
def world(tmp_path, monkeypatch):
    vals = _good(tmp_path)
    monkeypatch.setenv("HALLUSAE_ROOT", str(tmp_path / "orig"))       # where the activation caches are
    cfg = load_config(tmp_path / "config.yaml")
    cfg.paths.artifacts = tmp_path / "own_artifacts"                  # not this repository's
    return vals, cfg, tmp_path


def _check(world, only=None, load=False, **change):
    vals, cfg, _ = world
    return run_checks({**vals, **change}, cfg, only, LAYERS, LAYERS, load)


def _fails(rep) -> dict:
    return {c: r for s, c, r in rep.lines if s == "FAIL"}


def test_a_complete_set_passes(world):
    rep = _check(world, load=True)
    assert not rep.failed, rep.text()
    text = rep.text()
    assert len(rep.lines) >= 16 and all(l.startswith("PASS  ") for l in text.splitlines())
    for want in ("GS layers", "OLD manifest: run 'old': vanilla G=6 S=2 l0=2, 3 layers",
                 "OLD layer 3: loads on the CPU: 6 x 2, d=8, sha256 matches",
                 "KLE_OUT records.json: 300 generations of 50 questions; every record has the keys",
                 "KLE_OUT resid_last.npy: variant 'last' (KLE_VARIANT, the one the plan reads), shape [300, 4, 8]",
                 "KLE_OUT resid_mean.npy", "labels_rejudged.json: covers 300 of 300 records",
                 "your own files only", f"column {MEASURE!r}: 50 values, one per question",
                 "ID: id_rows.jsonl: 8 rows, 4 with label 1, splits ['test', 'train']",
                 "OOD activation cache: acts/ood_rows: every file is [4, T, 8] with gen_ids and gold_ids"):
        assert want in text, want
    assert str(world[2]) not in text                                 # names, not absolute paths
    assert not rep.warned
    plain = _check(world).text()
    assert "its size is what its header says; content not read (--load loads it on the CPU" in plain


def test_only_selects_the_variables(world):
    assert set(NEEDS) == {"repro", "health", "downstream", "probe"} and "ID" in VARIABLES
    for only, need in NEEDS.items():
        rep = _check(world, only, **{v: None for v in VARIABLES if v not in need})
        assert not rep.failed, (only, rep.text())                    # the others are not looked at
        got = {c.split()[0] for _, c, _ in rep.lines}
        assert got == set(need), only
        for v in need:                                               # and each needed one is
            assert v in _fails(_check(world, only, **{v: None})), (only, v)
    assert "reproduction check" in _check(world, "repro").text()
    assert "reproduction check" not in _check(world, "health").text()


def test_unset_and_missing_paths_fail(world):
    f = _fails(_check(world, **{v: None for v in VARIABLES}))
    assert set(f) == set(VARIABLES) and all("not set" in r for r in f.values())
    gone = str(world[2] / "nothing_here")
    f = _fails(_check(world, **{v: gone for v in VARIABLES}))
    assert set(f) == set(VARIABLES)
    assert "file 'nothing_here' not found" in f["GS"] and "directory 'nothing_here' not found" in f["KLE_OUT"]
    assert "jsonl not found" in f["ID"]


def test_gs_defects(world):
    vals, _, root = world
    Path(vals["GS"]).write_text(json.dumps({"1": 21, "2": 22}))
    assert "no entry for layer(s) [3]; has [1, 2]" in _fails(_check(world, "health"))["GS layers"]
    Path(vals["GS"]).write_text("[1, 2")
    assert "GS format" in _fails(_check(world, "health"))
    Path(vals["GS"]).write_text(json.dumps([1, 2, 3]))
    assert "GS format" in _fails(_check(world, "health"))


def test_old_run_defects(world):
    vals, _, root = world
    old = Path(vals["OLD"])
    good = old.read_text()
    m = json.loads(good)
    del m["layers"]["2"]
    old.write_text(json.dumps(m))
    assert "no layer(s) [2]; has [1, 3]" in _fails(_check(world, "health"))["OLD layers"]
    old.write_text("{ not json")
    assert "does not load" in _fails(_check(world, "health"))["OLD manifest"]
    old.write_text(good)
    w = root / "bsf" / "old" / "layer_03" / json.loads(good)["layers"]["3"]["weights"]
    blob = bytearray(w.read_bytes())
    blob[-1] ^= 1
    w.write_bytes(bytes(blob))                                       # same size, other content
    assert not _check(world, "health").failed                        # seen only when loaded
    f = _fails(_check(world, "health", load=True))
    assert list(f) == ["OLD layer 3"] and "does not load" in f["OLD layer 3"]
    w.write_bytes(bytes(blob[:1000]))                                # cut short: seen without --load
    assert "truncated" in _fails(_check(world, "health"))["OLD layer 3"]
    w.write_bytes(bytes(blob) + b"xx")
    assert "its header says" in _fails(_check(world, "health"))["OLD layer 3"]
    w.unlink()
    assert "weights file" in _fails(_check(world, "health"))["OLD layer 3"]
    shutil.rmtree(root / "bsf" / "old" / "layer_01")
    assert "not found from this repo" in _fails(_check(world, "health"))["OLD layer 1"]


def test_kle_out_defects(world):
    vals, _, root = world
    out = Path(vals["KLE_OUT"])
    lab = json.loads((out / "labels_rejudged.json").read_text())["labels"]
    (out / "labels_rejudged.json").write_text(json.dumps({"labels": dict(list(lab.items())[:10])}))
    assert "covers 10 of 300 records" in _fails(_check(world, "repro"))["KLE_OUT labels_rejudged.json"]
    (out / "labels_rejudged.json").unlink()
    assert "missing" in _fails(_check(world, "downstream"))["KLE_OUT labels_rejudged.json"]
    assert "missing" in _fails(_check(world))["KLE_OUT labels_rejudged.json"]
    rep = _check(world, "repro")                    # script 18 runs without them: a warning there
    assert not rep.failed and [c for _, c, _ in rep.warned] == ["KLE_OUT labels_rejudged.json"]
    assert "SQuAD-F1 labels only" in rep.warned[0][2] and "WARN  KLE_OUT labels_rejudged.json" in rep.text()
    np.save(out / "resid_pre.npy", np.zeros((300, NL, D + 1), np.float16))
    f = _fails(_check(world, "repro"))
    assert "expected [300, 4, 8]" in f["KLE_OUT resid_pre.npy"] and "KLE_OUT residuals" not in f
    for p in out.glob("resid_*.npy"):
        if p.name != "resid_pre.npy":
            p.unlink()
    assert "no resid_<variant>.npy has the right shape" in _fails(_check(world, "repro"))["KLE_OUT residuals"]
    (out / "resid_pre.npy").unlink()
    assert _fails(_check(world, "repro"))["KLE_OUT residuals"] == "no resid_<variant>.npy"
    recs = json.loads((out / "records.json").read_text())
    (out / "records.json").write_text(json.dumps([{k: v for k, v in r.items() if k != "q_index"} for r in recs]))
    assert ("300 of 300 records lack a key (first: record 0 lacks ['q_index'])"
            in _fails(_check(world, "repro"))["KLE_OUT records.json"])
    (out / "records.json").unlink()
    assert "missing or unreadable" in _fails(_check(world, "repro"))["KLE_OUT records.json"]


def test_every_record_is_checked(world):
    """A defect in one record that is not the first one."""
    vals, _, root = world
    path = Path(vals["KLE_OUT"]) / "records.json"
    recs = json.loads(path.read_text())
    broken = [dict(r) for r in recs]
    del broken[217]["accuracy"]
    path.write_text(json.dumps(broken))
    for only in ("repro", "downstream"):
        assert ("1 of 300 records lack a key (first: record 217 lacks ['accuracy'])"
                in _fails(_check(world, only))["KLE_OUT records.json"])
    broken = [dict(r) for r in recs]
    broken[5]["accuracy"], broken[9]["accuracy"] = "yes", None
    path.write_text(json.dumps(broken))
    assert ("2 of 300 records have a non-numeric accuracy (first: record 5: 'yes')"
            in _fails(_check(world, "repro"))["KLE_OUT records.json"])
    path.write_text(json.dumps({"records": recs}))
    assert "not a non-empty JSON list" in _fails(_check(world, "repro"))["KLE_OUT records.json"]


def test_the_position_the_plan_reads_must_be_there(world):
    """resid_<KLE_VARIANT>.npy, not just any resid_*.npy."""
    vals, _, root = world
    (Path(vals["KLE_OUT"]) / "resid_last.npy").unlink()             # resid_mean.npy is still there
    for only in (None, "downstream"):
        f = _fails(_check(world, only))
        assert list(f) == ["KLE_OUT resid_last.npy"], only
        assert "KLE_VARIANT = 'last'" in f["KLE_OUT resid_last.npy"] and "present: ['mean']" in f["KLE_OUT resid_last.npy"]
    rep = _check(world, "repro")                                     # script 18 tries what is there
    assert not rep.failed and [c for _, c, _ in rep.warned] == ["KLE_OUT resid_last.npy"]
    rep = _check(world, "downstream", KLE_VARIANT="mean")            # the plan told to read `mean`
    assert not rep.failed and not rep.warned
    assert "resid_mean.npy: variant 'mean' (KLE_VARIANT, the one the plan reads)" in rep.text()
    assert "KLE_VARIANT = 'pre'" in _fails(_check(world, KLE_VARIANT="pre"))["KLE_OUT resid_pre.npy"]


def test_kle_run_defects(world):
    vals, _, root = world
    pkl = Path(vals["KLE_RUN"]) / "files" / "uncertainty_measures.pkl"
    unc = pickle.loads(pkl.read_bytes())
    short = {"uncertainty_measures": {MEASURE: unc["uncertainty_measures"][MEASURE][:49]}}
    pkl.write_bytes(pickle.dumps(short))
    assert "records.json has 50 questions: not the same run" in _fails(_check(world, "repro"))["KLE_RUN measure"]
    pkl.write_bytes(pickle.dumps({"uncertainty_measures": {"heat_kernel_other": [0.1, 0.2]}}))
    f = _fails(_check(world, "repro"))["KLE_RUN measure"]
    assert "is not in the file" in f and "heat_kernel_other" in f
    pkl.write_bytes(pickle.dumps([1, 2, 3]))
    assert "does not load" in _fails(_check(world, "repro"))["KLE_RUN uncertainty_measures.pkl"]
    shutil.move(str(pkl), str(pkl.parent.parent / pkl.name))         # found beside files/ as well
    pkl.parent.parent.joinpath(pkl.name).write_bytes(pickle.dumps(unc))
    assert not _check(world, "repro").failed
    pkl.parent.parent.joinpath(pkl.name).unlink()
    assert "not found there or in files/" in _fails(_check(world, "repro"))["KLE_RUN uncertainty_measures.pkl"]


def test_corpus_defects(world):
    vals, _, root = world
    acts = root / "orig" / "artifacts" / "acts"
    (acts / "id_rows" / "id_rows5.npz").unlink()
    f = _fails(_check(world, "probe"))
    assert list(f) == ["ID activation cache"] and "1 of 8 rows have no <id>.npz (first: id_rows5)" in f["ID activation cache"]
    # every file is looked at (headers only), not only the first one
    last = sorted((acts / "ood_rows").glob("*.npz"))[-1]
    np.savez(last, acts=np.zeros((NL, 3, D + 1), np.float16), gen_ids=np.arange(3), gold_ids=np.arange(2))
    f = _fails(_check(world, "probe"))
    assert f["OOD activation cache"].startswith("1 of 8 files are not [4, T, 8]")
    assert f"(first: {last.stem}.npz acts has shape [4, 3, 9])" in f["OOD activation cache"]
    np.savez(last, acts=np.zeros((NL, 3, D), np.float16), gen_ids=np.arange(3))
    assert f"{last.stem}.npz lacks ['gold_ids']" in _fails(_check(world, "probe"))["OOD activation cache"]
    last.write_bytes(b"not a zip file")
    assert f"{last.stem}.npz unreadable" in _fails(_check(world, "probe"))["OOD activation cache"]
    for p in (acts / "ood_rows").glob("*.npz"):                      # another model's cache
        np.savez(p, acts=np.zeros((NL + 1, 3, D), np.float16), gen_ids=np.arange(3), gold_ids=np.arange(2))
    bsf_config._VALIDATED.clear()                                    # a new process validates again
    assert "expected [4, T, 8]" in _fails(_check(world, "probe"))["OOD activation cache"]
    shutil.rmtree(acts / "ood_rows")
    assert "No activation cache for 'ood_rows'" in _fails(_check(world, "probe"))["OOD activation cache"]
    rows = [json.loads(l) for l in Path(vals["ID"]).read_text().splitlines()]
    Path(vals["ID"]).write_text("".join(json.dumps({k: v for k, v in r.items() if k != "split"}) + "\n" for r in rows))
    assert "rows lack ['split']" in _fails(_check(world, "probe"))["ID"]


def _script(monkeypatch, name, argv) -> int:
    monkeypatch.setattr(sys, "argv", [name] + [str(a) for a in argv])
    try:
        runpy.run_path(str(ROOT / "scripts" / name), run_name="__main__")
    except SystemExit as e:
        return int(e.code or 0)
    return 0


def test_script_17_exit_code_and_flags(world, monkeypatch, capsys):
    vals, _, root = world
    for v in VARIABLES:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.delenv("HALLUSAE_ROOT")
    flags = ["--config", root / "config.yaml", "--layers", "1,2,3", "--repro-layers", "1-3", "--load",
             "--gs", vals["GS"], "--old", vals["OLD"], "--kle-out", vals["KLE_OUT"], "--kle-run", vals["KLE_RUN"],
             "--id", vals["ID"], "--ood", vals["OOD"], "--hallusae-root", root / "orig"]
    assert _script(monkeypatch, "17_check_inputs.py", flags) == 0
    out = capsys.readouterr().out
    assert "0 warned, 0 failed" in out and "FAIL" not in out and "PASS  OOD activation cache" in out
    monkeypatch.setenv("KLE_OUT", str(root / "elsewhere"))           # the environment is read too,
    env_flags = [f for i, f in enumerate(flags) if "--kle-out" not in (f, flags[i - 1])]
    assert _script(monkeypatch, "17_check_inputs.py", env_flags) == 1
    assert "FAIL  KLE_OUT: directory 'elsewhere' not found" in capsys.readouterr().out
    assert _script(monkeypatch, "17_check_inputs.py", flags) == 0    # and a flag overrides it
    capsys.readouterr()
    Path(vals["GS"]).write_text("{}")
    assert _script(monkeypatch, "17_check_inputs.py", flags + ["--only", "health"]) == 1
    out = capsys.readouterr().out
    assert "FAIL  GS layers: no entry for layer(s) [1, 2, 3]" in out and "1 failed" in out
    assert "KLE_OUT" not in out.split("\n", 1)[1]                    # --only health does not look there
    # --only health needs no reproduction layers: the default 23-35 must not be resolved
    # against a model that has fewer layers
    short = [f for i, f in enumerate(flags) if "--repro-layers" not in (f, flags[i - 1])]
    assert _script(monkeypatch, "17_check_inputs.py", short + ["--only", "health"]) == 1
    assert "FAIL  GS layers" in capsys.readouterr().out


def test_script_17_warns_without_failing(world, monkeypatch, capsys):
    """No re-judged labels and no resid_last.npy: --only repro passes with two warnings
    (script 18 runs on what is there); --only downstream fails; KLE_VARIANT is read."""
    vals, _, root = world
    out_dir = Path(vals["KLE_OUT"])
    (out_dir / "labels_rejudged.json").unlink()
    (out_dir / "resid_last.npy").unlink()
    for v in VARIABLES + ("KLE_VARIANT",):
        monkeypatch.delenv(v, raising=False)
    flags = ["--config", root / "config.yaml", "--layers", "1,2,3", "--repro-layers", "1-3",
             "--gs", vals["GS"], "--old", vals["OLD"], "--kle-out", vals["KLE_OUT"], "--kle-run", vals["KLE_RUN"]]
    assert _script(monkeypatch, "17_check_inputs.py", flags + ["--only", "repro"]) == 0
    out = capsys.readouterr().out
    assert "WARN  KLE_OUT labels_rejudged.json" in out and "WARN  KLE_OUT resid_last.npy" in out
    assert "2 warned, 0 failed" in out
    assert _script(monkeypatch, "17_check_inputs.py", flags + ["--only", "downstream"]) == 1
    out = capsys.readouterr().out
    assert "FAIL  KLE_OUT resid_last.npy" in out and "FAIL  KLE_OUT labels_rejudged.json" in out
    assert _script(monkeypatch, "17_check_inputs.py", flags + ["--only", "repro", "--kle-variant", "mean"]) == 0
    assert "1 warned, 0 failed" in capsys.readouterr().out            # only the labels now
    monkeypatch.setenv("KLE_VARIANT", "mean")
    assert _script(monkeypatch, "17_check_inputs.py", flags + ["--only", "repro"]) == 0
    assert "(KLE_VARIANT, the one the plan reads)" in capsys.readouterr().out


# ------------------------------------------------------------------ reproduction check
def _point(world, variant, labels):
    vals, cfg, _ = world
    quiet = lambda *a, **k: None
    lab = Path(vals["KLE_OUT"]) / "labels_rejudged.json" if labels == "rejudged" else None
    inp = dn.load_inputs(vals["KLE_OUT"], vals["KLE_RUN"], variant, lab, MEASURE, 0.5, log=quiet)
    E, meta = dn.featurizer_energies(parse_spec("r:raw"), inp, LAYERS, cfg, "cpu", log=quiet)
    return dn.set_metrics(E, [0, 1, 2], inp, "loo", None, 1, 3, 42, 0.5)["point"], inp, E, meta


def test_downstream_functions(world, tmp_path):
    vals, cfg, _ = world
    assert dn.resid_variants(vals["KLE_OUT"]) == ["last", "mean"]
    assert dn.load_kle(vals["KLE_RUN"], MEASURE).shape == (50,)
    with pytest.raises(SystemExit, match="not in uncertainty_measures.pkl"):
        dn.load_kle(vals["KLE_RUN"], "no_such_measure")
    with pytest.raises(SystemExit, match="not found"):
        dn.load_kle(tmp_path, MEASURE)
    points = {(v, l): _point(world, v, l) for v in ("last", "mean") for l in ("rejudged", "squad_f1")}
    p_last, inp, E, meta = points["last", "squad_f1"]
    assert E["loo"].shape == E["full"].shape == (300, 3) and meta["kind"] == "raw"
    assert inp["correct"].sum() == sum(r["accuracy"] > 0.5 and not r["is_most_likely"] for r in inp["recs"])
    assert len({p[1]["sig"] for p in points.values()}) == 2          # the labels change the centroid rows
    assert p_last["auroc_energy"] > points["mean", "squad_f1"][0]["auroc_energy"]   # the planted difference
    assert len({round(p[0]["auroc_energy"], 6) for p in points.values()}) == 4
    # the cache is used only for the rows, labels and weights it was written for
    cache, said = tmp_path / "e.npz", []
    spec, quiet = parse_spec("r:raw"), lambda *a, **k: None
    E1, _ = dn.featurizer_energies(spec, inp, LAYERS, cfg, "cpu", cache, log=said.append)
    E2, m2 = dn.featurizer_energies(spec, inp, LAYERS, cfg, "cpu", cache, log=said.append)
    other = points["last", "rejudged"][1]
    E3, _ = dn.featurizer_energies(spec, other, LAYERS, cfg, "cpu", cache, log=said.append)
    assert ["cache" in s for s in said] == [False, True, False]
    assert np.array_equal(E1["loo"], E["loo"]) and np.array_equal(E2["full"], E["full"]) and m2 == meta
    assert np.array_equal(E3["loo"], points["last", "rejudged"][2]["loo"]) and not np.array_equal(E3["loo"], E["loo"])
    with pytest.raises(SystemExit, match="has no layer"):
        dn.featurizer_energies(parse_spec(f"o:bsf:{vals['OLD']}"), inp, [0, 1], cfg, "cpu")
    # one layer or several: the row score is the mean over the chosen columns
    one = dn.set_metrics(E, [1], inp, "full", None, 1, 3, 42, 0.5)
    assert one["point"]["auroc_energy"] != p_last["auroc_energy"] and one["n_questions"] == 50


def test_compare_to_targets():
    point = {"auroc_energy": 0.7090, "auroc_kle": 0.8666, "auroc_both": 0.8751, "spearman_kle": 0.4252, "x": 1}
    got = dn.compare_to_targets(point, dn.TARGETS, 0.002)
    assert dn.TARGETS == {"auroc_energy": 0.7076, "auroc_kle": 0.8666, "auroc_both": 0.8750, "spearman_kle": 0.427}
    assert got["match"] and got["auroc_energy"]["diff"] == pytest.approx(0.0014) and set(got) == set(dn.TARGETS) | {"match"}
    tight = dn.compare_to_targets(point, dn.TARGETS, 0.001)
    assert not tight["match"] and [m for m in dn.TARGETS if not tight[m]["ok"]] == ["auroc_energy", "spearman_kle"]
    assert "unpublished" in dn.TARGET_NOTE and "not results of this repository" in dn.TARGET_NOTE


@pytest.mark.parametrize("variant,labels", [("mean", "squad_f1"), ("last", "rejudged")])
def test_script_18_names_the_planted_combination(world, monkeypatch, capsys, variant, labels):
    """Targets taken from one (position, labels) combination: the script must name that one."""
    vals, _, root = world
    want = _point(world, variant, labels)[0]
    capsys.readouterr()
    args = ["--config", root / "config.yaml", "--featurizer", "r:raw", "--layers", "1-3", "--device", "cpu",
            "--kle-out", vals["KLE_OUT"], "--kle-run", vals["KLE_RUN"], "--out", root / "out"]
    targets = ["--target-energy", want["auroc_energy"], "--target-kle", want["auroc_kle"],
               "--target-both", want["auroc_both"], "--target-spearman", want["spearman_kle"]]
    assert _script(monkeypatch, "18_repro_check.py", args + targets) == 0
    out = capsys.readouterr().out
    assert f"MATCH: position {variant!r} with the {labels} labels" in out and f"Set KLE_VARIANT={variant}" in out
    assert out.count("   MATCH") == 1 and ("drop it only" in out) == (labels == "squad_f1")
    text = (root / "out" / "repro_check.json").read_text()
    doc = json.loads(text)
    assert doc["matches"] == [{"variant": variant, "labels": labels}]
    assert [(r["variant"], r["labels"]) for r in doc["combinations"]] == [
        ("last", "rejudged"), ("last", "squad_f1"), ("mean", "rejudged"), ("mean", "squad_f1")]
    hit = next(r for r in doc["combinations"] if r["match"])
    assert hit["auroc_energy"]["value"] == pytest.approx(want["auroc_energy"], abs=1e-12)
    assert doc["layers"] == LAYERS and doc["tol"] == 0.002 and doc["kle_measure"] == MEASURE
    assert str(root) not in text and not re.search(r"/(home|root|Users)/", text)   # public names only
    # the default targets (the earlier analysis) are not met by synthetic data: exit code 1
    assert _script(monkeypatch, "18_repro_check.py", args) == 1
    out = capsys.readouterr().out
    assert "NO combination reproduces the targets" in out and "energies from cache" in out
    doc = json.loads((root / "out" / "repro_check.json").read_text())
    assert doc["matches"] == [] and doc["targets"] == dn.TARGETS


def test_script_18_without_rejudged_labels_and_with_env(world, monkeypatch, capsys):
    vals, _, root = world
    (Path(vals["KLE_OUT"]) / "labels_rejudged.json").unlink()
    monkeypatch.setenv("KLE_OUT", vals["KLE_OUT"])
    monkeypatch.setenv("KLE_RUN", vals["KLE_RUN"])
    args = ["--config", root / "config.yaml", "--featurizer", "r:raw", "--layers", "1-3", "--device", "cpu",
            "--variants", "last", "--out", root / "out"]
    assert _script(monkeypatch, "18_repro_check.py", args) == 1
    doc = json.loads((root / "out" / "repro_check.json").read_text())
    assert [(r["variant"], r["labels"]) for r in doc["combinations"]] == [("last", "squad_f1")]
    # a position that is not cached: a clear message, not a traceback from numpy
    monkeypatch.setattr(sys, "argv", ["18_repro_check.py"] + [str(a) for a in args[:-4]]
                        + ["--variants", "last,first", "--out", str(root / "out")])
    with pytest.raises(SystemExit, match=r"--variants first: no resid_<variant>.npy of that name in "
                                         r"kle_out; present: \['last', 'mean'\]"):
        runpy.run_path(str(ROOT / "scripts" / "18_repro_check.py"), run_name="__main__")
    monkeypatch.delenv("KLE_RUN")
    monkeypatch.delenv("GS", raising=False)
    with pytest.raises(SystemExit, match="give --gs"):
        runpy.run_path(str(ROOT / "scripts" / "18_repro_check.py"), run_name="__main__")
