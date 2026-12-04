"""Training-curve reader/plot and the run plan (presets, commands, GPU-hour model)."""
import json

import pytest

from bsf_text.config import load_config
from bsf_text.bsf_train import resolve_layers, train_opts
from bsf_text.plan import (group_totals, gpu_hours, load_plan, placeholders, select, substitute,
                           table, to_markdown, train_command)
from bsf_text.plots import CURVE_COLS, curve_table, plot_training, read_train_log
from bsf_text.train_cli import apply_overrides, build_parser


def _log(path, recs):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))


def test_read_train_log_dedupes_resume(tmp_path):
    f = tmp_path / "train_log.jsonl"
    _log(f, [{"step": 100, "recon": 0.5}, {"step": 200, "recon": 0.4}, {"step": 300, "recon": 0.9},
             {"step": 200, "recon": 0.35}, {"step": 300, "recon": 0.3}, {"step": 50, "recon": 0.7}])
    with open(f, "a") as fh:
        fh.write('{"step": 400, "rec')                      # a line cut off by a crash
    recs = read_train_log(f)
    assert [r["step"] for r in recs] == [50, 100, 200, 300]
    assert [r["recon"] for r in recs] == [0.7, 0.5, 0.35, 0.3]


def test_plot_training_writes_png_and_csv(tmp_path):
    runs = {}
    for name, off in (("plain", 0.0), ("auxk", 0.1)):
        runs[name] = tmp_path / name
        for layer in (23, 30):
            recs = []
            for i in range(1, 41):
                r = {"step": i * 10, "tokens": i * 10 * 64, "lr": 1e-3, "recon": 1.0 / i + off,
                     "loss": 1.0 / i, "dead_frac": max(0.0, 0.5 - 0.01 * i), "elapsed_s": float(i)}
                if name == "auxk":
                    r.update(aux=0.2, n_dead=3, n_aux=3)
                if i % 10 == 0:
                    r["heldout"] = {"nmse": 1.1 / i}
                recs.append(r)
            _log(runs[name] / f"layer_{layer:02d}" / "train_log.jsonl", recs)
    out = tmp_path / "fig" / "curves.png"
    rows = plot_training(runs, [23, 30], out, smooth=5)
    assert out.exists() and out.stat().st_size > 5000
    csv_text = out.with_suffix(".csv").read_text().splitlines()
    assert csv_text[0] == ",".join(CURVE_COLS)
    assert len(csv_text) == 1 + 2 * 2 * 40 == 1 + len(rows)
    t = curve_table(runs, [30])
    assert {r["layer"] for r in t} == {30} and sum(r["heldout_nmse"] is not None for r in t) == 8
    assert all(r["aux"] == 0.2 for r in t if r["run"] == "auxk")
    assert all(r["aux"] is None for r in t if r["run"] == "plain")


COST = {"gpu_h_per_layer": 21.0, "ref_atoms": 131072, "ref_tokens": 2e8, "auxk_factor": 1.3,
        "grassmannian_factor": 1.25}


def test_gpu_hours_reference_points():
    ref = {"layers": "30", "tokens": 2e8, "variant": "vanilla", "n_groups": 32768, "group_size": 4}
    assert gpu_hours(ref, COST) == pytest.approx(21.0)
    pilot = dict(ref, tokens=5e7, n_groups=8192)
    assert gpu_hours(pilot, COST) == pytest.approx(1.3125)
    assert gpu_hours(dict(pilot, auxk=True), COST) == pytest.approx(1.3125 * 1.3)
    assert gpu_hours(dict(pilot, variant="grassmannian"), COST) == pytest.approx(1.3125 * 1.25)
    assert gpu_hours(dict(pilot, layers="23,30,35"), COST) == pytest.approx(3 * 1.3125)
    assert gpu_hours(dict(pilot, layers="${X}", n_layers=2), COST) == pytest.approx(2 * 1.3125)


def test_every_preset_parses_and_dry_runs():
    plan = load_plan()
    rows = {r["name"]: r for r in table(plan)}
    manifests = set()
    for name, p in plan["presets"].items():
        cmd = train_command(name, p)
        assert cmd[:2] == ["python", "scripts/09_train_bsf.py"]
        cfg = load_config()
        a = build_parser().parse_args(cmd[2:])
        run_name, mpath = apply_overrides(cfg, a)
        b, t = cfg.bsf, cfg.bsf.train
        assert run_name == name == mpath.stem and mpath.parent.name == "manifests"
        manifests.add(mpath)
        assert int(b.n_groups) * int(b.group_size) == p["atoms"] == rows[name]["atoms"]
        assert int(b.l0) * int(b.group_size) == p["active_coords"]
        assert t.tokens_per_layer == int(p["tokens"]) and t.eval_every == 500
        assert cfg.seed == p["seed"] and b.variant == p["variant"]
        o = train_opts(b, t)                                   # also validates the options
        assert o["auxk"]["enabled"] is bool(p.get("auxk")) and o["dead_track"] == "exact"
        assert (o["schedule"] == "cosine") is (p.get("recipe") == "paper")
        if "$" not in str(p["layers"]):
            resolve_layers(a.layers)
        assert not a.pilot                                     # --pilot would set 8,192 atoms at S=1
    assert len(manifests) == len(plan["presets"])              # unique run names and manifests
    b4096 = build_parser().parse_args(train_command("x", plan["presets"]["a_auxk_paper_b4096"])[2:])
    cfg = load_config()
    apply_overrides(cfg, b4096)
    assert cfg.bsf.train.batch_size == 4096 and cfg.bsf.train.lr == 1e-4
    # --recipe paper on the command line reaches groups b-e and the optional group g;
    # group a compares the recipes itself
    paper = {r["name"]: r["cmd"] for r in table(plan, "paper")}
    assert "--recipe" in paper["b_bsf_s4"] and "--recipe" in paper["e_grass_s3"]
    assert "--recipe" not in paper["a_auxk"] and "--recipe" not in paper["a_noauxk"]
    for name, pr in plan["presets"].items():
        if pr["group"] in ("b", "c", "d", "e", "g"):
            assert paper[name][-2:] == ["--recipe", "paper"] or "--recipe" in paper[name], name
            got = build_parser().parse_args([x.replace("${EARLY_LAYER}", "8") for x in paper[name][2:]])
            assert got.recipe == "paper", name
    plain = {r["name"]: r["cmd"] for r in table(plan)}
    assert "--recipe" not in plain["g_early_topk"] and "--recipe" not in plain["g_early_bsf"]


def test_plan_table_totals():
    rows = table(load_plan())
    main = group_totals(select(rows))
    want = {"a": 14.2, "b": 95.6, "c": 27.3, "d": 10.2, "e": 17.1, "f": 19.4}
    assert set(main) == set(want)
    for g, h in want.items():
        assert main[g] == pytest.approx(h, abs=0.06), g
    assert sum(main.values()) == pytest.approx(183.8, abs=1.0)
    assert sum(h for g, h in main.items() if g != "f") == pytest.approx(164.4, abs=0.3)   # training
    by = {r["name"]: r["gpu_h"] for r in rows}
    assert by["b_topk_s1"] == pytest.approx(41.0, abs=0.06)
    assert by["b_relu_s1"] == pytest.approx(13.7, abs=0.06)
    assert by["b_topk_s1"] + by["b_bsf_s4"] == pytest.approx(81.9, abs=0.06)
    opt = [r for r in rows if r["optional"]]
    assert {r["name"] for r in opt} == {"a_auxk_paper_b4096", "a_runnerup_paper", "g_early_topk",
                                        "g_early_bsf", "f_units_early"}
    assert sum(r["gpu_h"] for r in opt) == pytest.approx(14.0, abs=0.06)
    assert [r["name"] for r in select(rows, groups=["c"])] == ["c_s2", "c_s8"]
    assert [r["name"] for r in select(rows, presets=["g_early_bsf"])] == ["g_early_bsf"]
    with pytest.raises(KeyError):
        select(rows, presets=["nope"])
    md = to_markdown(select(rows))
    assert md.count("\n| ") == len(select(rows)) and "| b_topk_s1 | b |" in md   # one line per row


def test_run_plan_refuses_unset_placeholder():
    rows = {r["name"]: r for r in table(load_plan())}
    cmd = rows["f_downstream"]["cmd"]
    assert placeholders(cmd) == ["GS", "KLE_OUT", "KLE_RUN", "OLD"]
    with pytest.raises(KeyError, match="KLE_RUN"):
        substitute(cmd, {"GS": "v.json", "KLE_OUT": "out", "OLD": "m.json"})
    with pytest.raises(KeyError):
        substitute(cmd, {"GS": "v.json", "KLE_OUT": "out", "OLD": "m.json", "KLE_RUN": ""})
    done = substitute(cmd, {"GS": "v.json", "KLE_OUT": "out", "OLD": "m.json", "KLE_RUN": "run"})
    assert "out/labels_rejudged.json" in done and not placeholders(done)
    assert placeholders(rows["a_auxk"]["cmd"]) == []
    assert placeholders(rows["g_early_bsf"]["cmd"]) == ["EARLY_LAYER"]


def test_readme_plan_table_is_current():
    """The table in the README is the generator's output, optional runs included."""
    from pathlib import Path
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    body = readme.split("<!-- plan-table:start -->")[1].split("<!-- plan-table:end -->")[0]
    rows = table(load_plan())
    assert body.strip() == to_markdown(select(rows, include_optional=True)).strip()


def test_auxk_arms_get_the_same_weight_and_budget():
    """The arms that are compared must not differ in the aux loss: one alpha for all, passed
    explicitly, and the same aux budget in coordinates (up to rounding to whole blocks)."""
    plan = load_plan()
    seen = {}
    for name, p in plan["presets"].items():
        cmd = train_command(name, p)
        cfg = load_config()
        apply_overrides(cfg, build_parser().parse_args(cmd[2:]))
        ax = train_opts(cfg.bsf, cfg.bsf.train)["auxk"]
        if not p.get("auxk"):
            assert "--auxk-alpha" not in cmd and not ax["enabled"]
            continue
        assert cmd[cmd.index("--auxk-alpha") + 1] == "0.03125", name      # explicit, not a default
        assert ax["alpha"] == 0.03125, name
        S = int(p["group_size"])
        seen[name] = (ax["alpha"], ax["select"], ax["k"] * S)
        if ax["select"] == "dead":
            assert 512 - S < ax["k"] * S <= 512, name                     # 512 coordinates, whole blocks
            if 512 % S == 0:
                assert ax["k"] * S == 512, name
        else:                                                             # runner_up: the next l0 blocks
            assert ax["k"] == int(p["l0"]), name
    assert len(seen) == 18 and {a for a, _, _ in seen.values()} == {0.03125}
    assert seen["b_topk_s1"] == seen["b_bsf_s4"] == seen["c_s2"] == seen["c_s8"] == (0.03125, "dead", 512)
    assert seen["e_grass_s3"] == (0.03125, "dead", 510)                   # 170 blocks of 3


def test_every_trained_run_is_read_by_an_evaluation():
    """No run is trained for nothing: each preset's manifest (group a: its run directory, for
    the training curves) appears in at least one evaluation command, the evaluation scripts
    exist, and the downstream runs have enough resamples for the Holm column to be able to
    pass 0.05."""
    from pathlib import Path
    from bsf_text.stats import holm_floor
    plan = load_plan()
    rows = table(plan)
    evals = {r["name"]: r["cmd"] for r in rows if r["kind"] == "eval"}
    text = " ".join(" ".join(c) for c in evals.values())
    unread = [n for n, p in plan["presets"].items()
              if f"results/manifests/{n}.json" not in text and f"artifacts/bsf/{n}" not in text
              and not p.get("optional")]
    assert unread == [], unread
    for n in ("g_early_topk", "g_early_bsf", "b_relu_s1", "d_topk_seed0", "d_bsf_seed2"):
        assert f"results/manifests/{n}.json" in text, n
    for name, cmd in evals.items():
        assert cmd[0] == "python" and (Path(__file__).resolve().parents[1] / cmd[1]).exists(), name
    assert evals["f_toy_calibration"] == ["python", "scripts/16_toy_calibration.py"]
    assert next(r for r in rows if r["name"] == "f_toy_calibration")["gpu_h"] == 0.0
    for name, n_feat, n_sets in (("f_downstream", 5, 4), ("f_downstream_L30", 5, 1)):
        cmd = evals[name]
        assert cmd.count("--featurizer") == n_feat
        boot = int(cmd[cmd.index("--boot") + 1])
        n_rows = n_feat * (n_feat - 1) // 2 * n_sets * 7              # pairs x layer sets x metrics
        assert holm_floor(n_rows, boot) < 0.05, name
    assert holm_floor(280, 20000) == pytest.approx(0.028, abs=0.0005)
