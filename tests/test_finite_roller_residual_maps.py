import json

from examples.analyze_finite_roller_residual_maps import _saved_progress


def test_saved_progress_counts_each_heartbeat_linear_attempt(tmp_path):
    events = [
        {"stage": "setup", "iteration": 0, "nonlinear_residual_l2": 1.0},
        {"stage": "linear_solve", "iteration": 0, "recovery": 0},
        {"stage": "linear_validation", "iteration": 0, "gmres_iterations": 10},
        {"stage": "linear_solve", "iteration": 0, "recovery": 1},
        {"stage": "linear_validation", "iteration": 0, "gmres_iterations": 20},
        {"stage": "linear_solve", "iteration": 0, "recovery": 2},
        {"stage": "linear_validation", "iteration": 0, "gmres_iterations": 30},
        {
            "stage": "correction_complete",
            "iteration": 0,
            "nonlinear_residual_l2": 1.0,
            "accepted_step_alpha": 0.0625,
            "accepted_recovery": 2,
        },
    ]
    heartbeat = tmp_path / "run_heartbeat.jsonl"
    heartbeat.write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )

    progress = _saved_progress(tmp_path)

    assert progress[0]["linear_model_attempts"] == 3
    assert progress[0]["gmres_iterations_sum"] == 60
    assert progress[0]["accepted_alpha"] == 0.0625
    assert progress[0]["accepted_recovery"] == 2
