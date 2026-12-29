"""`horizon demo`: the first command a new user runs."""

import json

from concordance.cli import DEMO_STRATEGY, demo_panel, main


def test_demo_runs_and_leaves_the_warmup_out_of_the_metrics(tmp_path):
    main(["demo", "--engines", "ref,vbt", "--out", str(tmp_path / "run")])
    res = json.loads((tmp_path / "run" / "result.json").read_text())
    assert res["status"] == "ok", res["diagnostics"]
    assert res["metrics"]["n_fills"] > 0
    # examples/swing_pullback.py has a 200-session trend: warmup() = 200 + 1, so sessions
    # 0..200 cannot trade and performance is measured from session 201.
    assert DEMO_STRATEGY.name == "swing_pullback.py"
    assert res["metrics"]["start"] == str(demo_panel().sessions[201].date())
