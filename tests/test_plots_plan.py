"""Training-curve reader/plot and the run plan (presets, commands, GPU-hour model)."""
import json

import pytest

from bsf_text.config import load_config
from bsf_text.bsf_train import resolve_layers, train_opts
from bsf_text.plan import (MEMORY_COLUMNS, check_options, check_status, cleanup_command, fit_word,
                           group_totals, gpu_hours, load_plan, memory_markdown, memory_summary,
                           memory_table, placeholder_defaults, placeholders, preset_estimate,
                           script_accepts, select, split_totals, substitute, table, to_markdown,
                           train_command)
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
        assert o["auxk"]["enabled"] is bool(p.get("auxk"))
        # every run of the plan tracks dead blocks exactly; the one exception is the literal
        # control of the earlier plan, which is trained like the earlier run (sampled, no AuxK)
        assert o["dead_track"] == ("sampled" if name == "h_b1_control" else "exact"), name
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
    assert "--recipe" in paper["m_s1"] and "--recipe" not in paper["h_b1_control"]
    for name, pr in plan["presets"].items():
        if pr["group"] in ("b", "c", "d", "e", "g", "m"):
            assert paper[name][-2:] == ["--recipe", "paper"] or "--recipe" in paper[name], name
            got = build_parser().parse_args([x.replace("${EARLY_LAYER}", "8") for x in paper[name][2:]])
            assert got.recipe == "paper", name
    plain = {r["name"]: r["cmd"] for r in table(plan)}
    assert "--recipe" not in plain["g_early_topk"] and "--recipe" not in plain["g_early_bsf"]


def test_plan_table_totals():
    rows = table(load_plan())
    main = group_totals(select(rows))
    main = group_totals([r for r in select(rows) if not r["check"]])   # checks are not counted
    # f: the reproduction check runs every cached position and both label sets (1.0, was 0.5);
    # f1: the layer-30 evaluations for the first answer on one GPU
    want = {"a": 14.2, "b": 95.6, "c": 27.3, "d": 10.2, "e": 17.1, "f": 19.9, "f1": 4.1}
    assert set(main) == set(want)
    for g, h in want.items():
        assert main[g] == pytest.approx(h, abs=0.06), g
    assert sum(main.values()) == pytest.approx(188.4, abs=1.0)
    assert sum(h for g, h in main.items() if g not in ("f", "f1")) == pytest.approx(164.4, abs=0.3)   # training
    parts = dict(split_totals(select(rows, include_optional=True)))
    assert parts["memory checks, not counted"] == {"m": pytest.approx(0.6)}
    assert "m" not in parts["GPU-h (estimate)"] and "m" not in parts["optional, in addition"]
    assert parts["GPU-h (estimate)"] == pytest.approx(main)
    by = {r["name"]: r["gpu_h"] for r in rows}
    assert by["b_topk_s1"] == pytest.approx(41.0, abs=0.06)
    assert by["b_relu_s1"] == pytest.approx(13.7, abs=0.06)
    assert by["b_topk_s1"] + by["b_bsf_s4"] == pytest.approx(81.9, abs=0.06)
    opt = [r for r in rows if r["optional"]]
    assert {r["name"] for r in opt} == {"a_auxk_paper_b4096", "a_runnerup_paper", "g_early_topk",
                                        "g_early_bsf", "f_units_early", "h_b1_control",
                                        "h_health_control"}
    assert sum(r["gpu_h"] for r in opt if r["group"] != "h") == pytest.approx(14.0, abs=0.06)
    assert by["h_b1_control"] == pytest.approx(63.0) and by["h_health_control"] == 3.0
    assert [r["name"] for r in select(rows, groups=["c"])] == ["c_s2", "c_s8"]
    assert [r["name"] for r in select(rows, presets=["g_early_bsf"])] == ["g_early_bsf"]
    with pytest.raises(KeyError):
        select(rows, presets=["nope"])
    md = to_markdown(select(rows))
    assert md.count("\n| ") == len(select(rows)) and "| b_topk_s1 | b |" in md   # one line per row


def test_run_plan_refuses_unset_placeholder():
    rows = {r["name"]: r for r in table(load_plan())}
    cmd = rows["f_downstream"]["cmd"]
    assert placeholders(cmd) == ["GS", "KLE_OUT", "KLE_RUN", "OLD"]       # KLE_VARIANT has a default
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
    assert len(seen) == 24 and {a for a, _, _ in seen.values()} == {0.03125}   # 18 runs + 6 checks
    for chk, run in (("m_s1", "b_topk_s1"), ("m_s4", "b_bsf_s4"), ("m_s2", "c_s2"), ("m_s8", "c_s8"),
                     ("m_relu_s1", "b_relu_s1"), ("m_grass_s3", "e_grass_s3")):
        assert seen[chk] == seen[run], chk                                # a check tests the run's own AuxK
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
              and not p.get("optional") and not p.get("check")]       # a memory check is not a result
    assert unread == [], unread
    assert "results/manifests/h_b1_control.json" in text             # the optional control is read too
    assert not any(f"/{n}.json" in text or f"artifacts/bsf/{n}" in text
                   for n, p in plan["presets"].items() if p.get("check"))
    for n in ("g_early_topk", "g_early_bsf", "b_relu_s1", "d_topk_seed0", "d_bsf_seed2"):
        assert f"results/manifests/{n}.json" in text, n
    for name, cmd in evals.items():
        assert cmd[0] == "python" and (Path(__file__).resolve().parents[1] / cmd[1]).exists(), name
    assert evals["f_toy_calibration"] == ["python", "scripts/16_toy_calibration.py"]
    assert next(r for r in rows if r["name"] == "f_toy_calibration")["gpu_h"] == 0.0
    for name, n_feat, n_sets in (("f_downstream", 5, 4), ("f_downstream_L30", 5, 1),
                                 ("f1_downstream", 5, 1)):
        cmd = evals[name]
        assert cmd.count("--featurizer") == n_feat
        boot = int(cmd[cmd.index("--boot") + 1])
        n_rows = n_feat * (n_feat - 1) // 2 * n_sets * 7              # pairs x layer sets x metrics
        assert holm_floor(n_rows, boot) < 0.05, name
    assert holm_floor(280, 20000) == pytest.approx(0.028, abs=0.0005)


# ------------------------------------------------------------------ small cards, one GPU
def _parse(cmd, **env):
    return build_parser().parse_args(substitute(cmd, {"EARLY_LAYER": "8", **env})[2:])


def test_placeholder_defaults():
    cmd = ["python", "x.py", "--variant", "${KLE_VARIANT:-last}", "--kle-out", "${KLE_OUT}",
           "--labels", "${KLE_OUT}/labels.json", "--tag", "a${T:-}b"]
    assert placeholders(cmd) == ["KLE_OUT"]                             # only this one is required
    assert placeholder_defaults(cmd) == {"KLE_VARIANT": "last", "T": ""}
    assert substitute(cmd, {"KLE_OUT": "o"})[3:] == ["last", "--kle-out", "o", "--labels",
                                                     "o/labels.json", "--tag", "ab"]
    assert substitute(cmd, {"KLE_OUT": "o", "KLE_VARIANT": "mean", "T": "x"})[3] == "mean"
    assert substitute(cmd, {"KLE_OUT": "o", "KLE_VARIANT": ""})[3] == "last"   # empty = not set
    with pytest.raises(KeyError, match="KLE_OUT"):
        substitute(cmd, {"KLE_VARIANT": "mean"})
    rows = {r["name"]: r for r in table(load_plan())}
    for name in ("f_downstream", "f_downstream_L30", "f1_downstream"):
        assert placeholder_defaults(rows[name]["cmd"]) == {"KLE_VARIANT": "last"}, name
        env = {"GS": "g", "OLD": "o", "KLE_OUT": "k", "KLE_RUN": "r"}
        got = substitute(rows[name]["cmd"], env)
        assert got[got.index("--variant") + 1] == "last"
        got = substitute(rows[name]["cmd"], dict(env, KLE_VARIANT="mean"))
        assert got[got.index("--variant") + 1] == "mean"
    repro = rows["f_repro"]["cmd"]                                       # the check tries every position
    assert repro[:2] == ["python", "scripts/18_repro_check.py"] and "--variant" not in repro
    assert placeholders(repro) == ["GS", "KLE_OUT", "KLE_RUN"]


def test_memory_checks_cover_every_full_size_shape():
    plan = load_plan()
    shape = lambda p: (p["variant"], int(p["n_groups"]), int(p["group_size"]), int(p["l0"]))
    full = {shape(p) for p in plan["presets"].values()
            if not p.get("check") and int(p["n_groups"]) * int(p["group_size"]) >= 131070 and p.get("auxk")}
    checks = {n: p for n, p in plan["presets"].items() if p.get("check")}
    assert {shape(p) for p in checks.values()} == full and len(checks) == len(full) == 6
    rows = {r["name"]: r for r in table(plan)}
    for name, p in checks.items():
        a = _parse(rows[name]["cmd"])
        assert p["group"] == "m" and rows[name]["check"] and not rows[name]["optional"]
        # 30 normal steps, then 30 with every block dead; the matched pair at its deepest layer
        deepest = "35" if name in ("m_s1", "m_s4") else "30"
        assert (a.layers, a.layers_per_pass, a.max_steps, a.all_dead_from_step) == (deepest, 1, 60, 31)
        assert a.dead_window_tokens is None
        assert a.auxk and a.auxk_alpha == 0.03125 and a.overwrite     # a check starts fresh every time
        cfg = load_config()
        apply_overrides(cfg, a)
        o = train_opts(cfg.bsf, cfg.bsf.train)
        assert o["all_dead_from_step"] == 31 and o["auxk"]["enabled"] and o["batch_size"] == 4096
        assert o["dead_window_tokens"] == 10_000_000                  # the first half is a normal run
    full_layers = {shape(p): max(int(x) for x in str(p["layers"]).split(","))
                   for p in plan["presets"].values() if not p.get("check") and shape(p) in full}
    assert {shape(p): int(p["layers"]) for p in checks.values()} == full_layers
    md = to_markdown(select(table(plan), include_optional=True))
    assert "| m_s1 (check) | m |" in md and "Memory checks (60 steps each), not counted: m 0.6" in md
    assert "; all 188.3." in md.splitlines()[-3]


def test_forwarded_options_reach_the_right_commands():
    plan = load_plan()
    rows = {r["name"]: r for r in table(plan, auxk_batch_frac=0.25, config="my.yaml",
                                        min_free_gb="auto", max_loaded=2)}
    for name, p in plan["presets"].items():
        cmd = rows[name]["cmd"]
        assert ("--auxk-batch-frac" in cmd) is bool(p.get("auxk")), name   # every AuxK arm, checks too
        assert cmd[-2:] == ["--config", "my.yaml"] and "--min-free-gb" in cmd, name
        a = _parse(cmd)
        cfg = load_config()
        apply_overrides(cfg, a)
        o = train_opts(cfg.bsf, cfg.bsf.train)
        assert o["auxk"].get("batch_frac", 1.0) == (0.25 if p.get("auxk") else 1.0), name
        assert cfg.bsf.train.min_free_gb == "auto" and a.config == "my.yaml"
    fracs = {_parse(rows[n]["cmd"]).auxk_batch_frac for n, p in plan["presets"].items() if p.get("auxk")}
    assert fracs == {0.25}                                              # the arms stay identical
    takes_config = {"10_eval_featurizers.py", "11_block_rank.py", "12_units.py", "13_downstream_kle.py",
                    "14_transfer_probe.py", "17_check_inputs.py", "18_repro_check.py"}
    takes_max_loaded = {"10_eval_featurizers.py", "12_units.py"}
    for r in rows.values():
        if r["kind"] != "eval":
            continue
        script = r["cmd"][1].split("/")[1]
        assert ("--config" in r["cmd"]) is (script in takes_config), r["name"]
        assert ("--max-loaded" in r["cmd"]) is (script in takes_max_loaded), r["name"]
        assert script_accepts(r["cmd"][1], "--config") is (script in takes_config)
    assert script_accepts("scripts/09_train_bsf.py", "--config")        # defined in train_cli.py
    assert not script_accepts("scripts/15_plot_training.py", "--config")
    plain = {r["name"]: r["cmd"] for r in table(plan)}                  # nothing is added unasked
    assert all("--config" not in c and "--max-loaded" not in c and "--auxk-batch-frac" not in c
               and "--min-free-gb" not in c and "--train-device" not in c and "--trim-gemma" not in c
               for c in plain.values())
    assert [n for n, c in plain.items() if "--batch-size" in c] == ["a_auxk_paper_b4096"]


def test_memory_remedies_reach_every_training_command():
    """--train-device, --trim-gemma and --batch-size go to every training preset, the
    checks included, and to no evaluation. A preset that sets its own batch keeps it."""
    plan = load_plan()
    rows = {r["name"]: r for r in table(plan, train_device="cuda:1", trim_gemma=True, batch_size=2048)}
    for name, p in plan["presets"].items():
        a = _parse(rows[name]["cmd"])
        cfg = load_config()
        apply_overrides(cfg, a)
        assert cfg.bsf.train.device == "cuda:1" and cfg.bsf.train.trim_gemma is True, name
        want = 4096 if name == "a_auxk_paper_b4096" else 2048
        assert int(cfg.bsf.train.batch_size) == want and rows[name]["cmd"].count("--batch-size") == 1, name
        assert train_opts(cfg.bsf, cfg.bsf.train)["batch_size"] == want     # stored: it changes numbers
    assert all("--trim-gemma" not in r["cmd"] and "--train-device" not in r["cmd"]
               and "--batch-size" not in r["cmd"] for r in rows.values() if r["kind"] == "eval")
    assert check_options(rows["m_s1"]["cmd"]) == "--batch-size 2048 --train-device cuda:1 --trim-gemma"
    assert check_options({r["name"]: r for r in table(plan)}["m_s1"]["cmd"]) == "-"
    paper = {r["name"]: r for r in table(plan, recipe="paper", auxk_batch_frac=0.5)}
    assert check_options(paper["m_s4"]["cmd"]) == "--recipe paper --auxk-batch-frac 0.5"


def test_readme_memory_table_is_current():
    """The table of memory estimates in the README is the generator's output, and the
    generator uses the estimate of script 09 for each preset."""
    from pathlib import Path
    from bsf_text.memory import MARGIN_GIB
    plan = load_plan()
    md = memory_markdown(plan)
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    body = readme.split("<!-- memory-table:start -->")[1].split("<!-- memory-table:end -->")[0]
    assert body.strip() == md.strip()
    rows = {l.split(" | ")[0].strip("| ").split(" ")[0]: [c.strip(" |") for c in l.split(" | ")[1:]]
            for l in md.splitlines() if l.startswith("| ") and "preset" not in l}
    assert list(rows) == ["b_topk_s1", "b_bsf_s4", "b_relu_s1", "c_s2", "c_s8", "e_grass_s3"]
    assert all(len(c) == len(MEMORY_COLUMNS) for c in rows.values())
    cmd = {r["name"]: r["cmd"] for r in table(plan)}["b_topk_s1"]
    e = preset_estimate(cmd)
    assert e["deepest_trained"] == 35 and e["layers_per_pass"] == 1 and e["auxk"]
    assert rows["b_topk_s1"][0] == f"{e['base_gib']:.1f} / {e['worst_gib']:.1f} no" == "45.6 / 51.0 no"
    t = preset_estimate(cmd, ["--trim-gemma"])
    assert t["trimmed_layers"] == 6 and rows["b_topk_s1"][2].startswith(f"{t['base_gib']:.1f} / ")
    # judged against the free memory of an idle card, as the preflight judges it
    from bsf_text.plan import EMPTY_CARD_USED_GIB as idle
    assert fit_word(e, 47.7) == "no" and fit_word(e, e["worst_gib"] + MARGIN_GIB + idle) == "fits"
    assert fit_word(e, e["worst_gib"] + MARGIN_GIB) == "tight"
    assert fit_word(e, e["worst_gib"] + idle + 0.5) == "tight"
    sep = preset_estimate(cmd, ["--train-device", "cuda:1"])
    assert sep["separate_device"] and rows["b_topk_s1"][-1].endswith("fits")


def test_layers_override_keeps_the_run_name():
    plan = load_plan()
    base = {r["name"]: r for r in table(plan)}
    rows = {r["name"]: r for r in table(plan, layers="30")}
    for name in ("b_topk_s1", "b_bsf_s4"):
        a, b = _parse(rows[name]["cmd"]), _parse(base[name]["cmd"])
        assert (a.layers, b.layers) == ("30", "23,30,35")
        assert a.run_name == b.run_name == name and a.manifest == b.manifest   # extendable later
        assert rows[name]["layers"] == "30"
        assert rows[name]["gpu_h"] == pytest.approx(base[name]["gpu_h"] / 3)
        other = {k: v for k, v in vars(a).items() if k != "layers"}
        assert other == {k: v for k, v in vars(b).items() if k != "layers"}    # nothing else changes
    assert rows["g_early_bsf"]["layers"] == "30" and "${EARLY_LAYER}" not in rows["g_early_bsf"]["cmd"]
    assert rows["m_s1"]["cmd"] == base["m_s1"]["cmd"]                  # checks are not touched
    assert all(rows[n]["cmd"] == base[n]["cmd"] for n, r in base.items() if r["kind"] == "eval")


def test_first_answer_group_and_the_literal_control():
    plan = load_plan()
    rows = table(plan)
    f1 = [r for r in rows if r["group"] == "f1"]
    assert [r["name"] for r in f1] == ["f1_health_splice", "f1_block_rank", "f1_units",
                                       "f1_downstream", "f1_probe"]
    outs = set()
    for r in f1:
        c = r["cmd"]
        assert c[c.index("--layers") + 1] == "30" and not r["optional"], r["name"]
        text = " ".join(c)
        assert "b_topk_s1.json" in text and "b_bsf_s4.json" in text and "${OLD}" in text
        assert not any(n in text for n in ("b_relu_s1", "c_s2", "c_s8", "e_grass_s3", "d_"))
        outs.add(c[c.index("--out") + 1])
    assert len(outs) == 5 and all(o.startswith("results/first_L30/") for o in outs)
    f_outs = {c[c.index("--out") + 1] for c in (r["cmd"] for r in rows if r["group"] == "f") if "--out" in c}
    assert not outs & f_outs
    assert [r["name"] for r in select(rows, groups=["f"])] == [r["name"] for r in rows
                                                               if r["group"] == "f" and not r["optional"]]
    br = next(r for r in f1 if r["name"] == "f1_block_rank")["cmd"]
    assert br[br.index("--control-from") + 1] == "topk" and br.count("--featurizer") == 3
    # the literal block-size-1 control of the earlier plan: like the earlier run, optional
    h = plan["presets"]["h_b1_control"]
    a = _parse(next(r for r in rows if r["name"] == "h_b1_control")["cmd"])
    cfg = load_config()
    apply_overrides(cfg, a)
    o = train_opts(cfg.bsf, cfg.bsf.train)
    assert h["optional"] and (cfg.bsf.n_groups, cfg.bsf.group_size, cfg.bsf.l0) == (131072, 1, 32)
    assert cfg.bsf.train.tokens_per_layer == 200_000_000 and a.layers == "23,30,35"
    assert not o["auxk"]["enabled"] and o["dead_track"] == "sampled" and a.layers_per_pass == 1
    ev = next(r for r in rows if r["name"] == "h_health_control")
    assert ev["optional"] and "${OLD}" in " ".join(ev["cmd"]) and "h_b1_control.json" in " ".join(ev["cmd"])
    assert ev["cmd"][ev["cmd"].index("--out") + 1] == "results/eval_b1_control"


def test_memory_summary_reads_the_check_logs(tmp_path):
    base = {"step": 30, "phase": "base", "gpu_alloc_gib": 40.0, "gpu_reserved_gib": 41.0, "s_per_step": 1.0,
            "n_dead": 0, "n_aux": 0}
    for name, alloc in (("m_s1", 45.25), ("m_s4", 44.0)):
        _log(tmp_path / name / "layer_30" / "train_log.jsonl",
             [base, {"step": 60, "phase": "all_dead", "gpu_alloc_gib": alloc, "gpu_reserved_gib": alloc + 1.5,
                     "s_per_step": 1.25, "n_dead": 131072, "n_aux": 512}])
    _log(tmp_path / "m_cpu" / "layer_30" / "train_log.jsonl",
         [{"step": 30, "phase": "base", "s_per_step": 0.5}, {"step": 60, "phase": "all_dead", "s_per_step": 0.5}])
    _log(tmp_path / "m_oom" / "layer_30" / "train_log.jsonl", [base])         # died in the second half
    _log(tmp_path / "m_two" / "layer_30" / "train_log.jsonl",
         [dict(base, gemma_gpu_reserved_gib=19.0),
          {"step": 60, "phase": "all_dead", "gpu_alloc_gib": 24.0, "gpu_reserved_gib": 26.0, "s_per_step": 1.0,
           "gemma_gpu_reserved_gib": 19.5, "n_dead": 5, "n_aux": 5}])
    names = ["m_s1", "m_s4", "m_cpu", "m_oom", "m_missing"]
    rows = memory_summary(names, tmp_path, {"m_oom": 12, "m_missing": 1}, {"m_s1": "--trim-gemma"})
    assert rows[0] == {"name": "m_s1", "status": "OK", "options": "--trim-gemma", "layer": 30, "step": 60,
                       "base_alloc_gib": 40.0, "base_reserved_gib": 41.0, "alloc_gib": 45.25,
                       "reserved_gib": 46.75, "gemma_reserved_gib": None, "s_per_step_base": 1.0,
                       "s_per_step_dead": 1.5, "n_dead": 131072, "n_aux": 512}
    assert rows[2]["alloc_gib"] is None and rows[2]["s_per_step_dead"] == 0.5
    assert rows[3]["status"] == "OUT OF MEMORY" and rows[3]["base_reserved_gib"] == 41.0
    assert rows[3]["alloc_gib"] is None and rows[3]["step"] == 30
    assert rows[4] == {"name": "m_missing", "status": "FAILED (exit 1)", "options": "-", "layer": None, "step": None}
    lines = memory_table(rows).splitlines()
    assert "before AuxK" in lines[0] and "every block dead" in lines[0] and "status" in lines[0]
    assert "alloc / resv" in lines[1] and len(lines) == 7 and "Gemma card" not in lines[0]
    assert "40.0 / 41.0" in lines[2] and "45.2 / 46.8" in lines[2] and "131072" in lines[2]
    assert "--trim-gemma" in lines[2] and lines[2].rstrip().endswith("OK")
    assert "- / -" in lines[4]                                          # a CPU run: no GPU figures
    assert "40.0 / 41.0" in lines[5] and lines[5].rstrip().endswith("OUT OF MEMORY")
    assert "no train log from this run" in lines[6] and lines[6].endswith("FAILED (exit 1)")
    two = memory_table(memory_summary(["m_two"], tmp_path))             # the trainer on its own card
    assert "Gemma card" in two and "19.5" in two and "24.0 / 26.0" in two
    # a log from an earlier attempt is not this run's log
    import time
    old = memory_summary(["m_s1"], tmp_path, {"m_s1": 1}, since={"m_s1": time.time() + 60})
    assert old == [{"name": "m_s1", "status": "FAILED (exit 1)", "options": "-", "layer": None, "step": None}]
    assert check_status(0) == "OK" and check_status(12) == "OUT OF MEMORY" and check_status(None) == "not run"
    cmd = cleanup_command(["m_s1", "m_s4"])
    assert cmd == ("rm -rf artifacts/bsf/m_s1 artifacts/bsf/m_s4 && rm -f results/manifests/m_s1.json "
                   "results/manifests/m_s4.json")
