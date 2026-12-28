"""Comprehensive test suite for fed-sim."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from config import SimulationConfig
from main import main as cli_main
from src.pipeline import FederatedLearningPipeline
from src.utils import (
    compute_client_label_counts,
    compute_label_skew,
    set_seed,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_deterministic_reproducibility_and_validation() -> None:
    """Identical seeds produce identical trajectories; invalid configs fail fast."""
    cfg = SimulationConfig(num_clients=4, num_rounds=3, seed=99)
    res1 = FederatedLearningPipeline(cfg).run(verbose=False)
    res2 = FederatedLearningPipeline(cfg).run(verbose=False)

    assert [r.test_accuracy for r in res1.round_history] == [
        r.test_accuracy for r in res2.round_history
    ]
    assert [r.mean_client_drift for r in res1.round_history] == [
        r.mean_client_drift for r in res2.round_history
    ]

    with pytest.raises(ValueError):
        SimulationConfig(alpha=-0.1)
    with pytest.raises(ValueError):
        SimulationConfig(epsilon=0.0)
    with pytest.raises(ValueError):
        SimulationConfig(dp_mechanism="invalid")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"num_samples": 0}, "num_samples must be >= 1"),
        ({"num_samples": -5}, "num_samples must be >= 1"),
        ({"num_features": 0}, "num_features must be >= 1"),
        ({"num_informative": 0}, "num_informative must be >= 1"),
        ({"num_classes": 1}, "num_classes must be >= 2"),
        ({"num_classes": -5}, "num_classes must be >= 2"),
    ],
)
def test_config_rejects_invalid_dataset_shape(overrides: dict[str, object], message: str) -> None:
    """Dataset-shape fields are validated at config time, not deep in make_classification."""
    with pytest.raises(ValueError, match=message):
        SimulationConfig(**overrides)  # type: ignore[arg-type]


def test_config_accepts_valid_dataset_shape() -> None:
    for overrides in (
        {"num_samples": 2000, "num_features": 12, "num_informative": 10, "num_classes": 4},
        {"num_samples": 1, "num_features": 1, "num_informative": 1, "num_classes": 2},
    ):
        SimulationConfig(**overrides)  # type: ignore[arg-type]


def test_cli_smoke_run() -> None:
    """CLI entrypoint runs cleanly end-to-end with requested flags."""
    exit_code = cli_main(["--num-clients", "4", "--num-rounds", "6", "--epsilon", "2.0"])
    assert exit_code == 0

    proc = subprocess.run(
        [
            sys.executable,
            "main.py",
            "--num-clients",
            "4",
            "--num-rounds",
            "4",
            "--epsilon",
            "2.0",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Simulation Complete:" in proc.stdout


class _FakeResult:
    def __init__(self, final_accuracy: float, final_loss: float = 0.0) -> None:
        self.final_accuracy = final_accuracy
        self.final_loss = final_loss


def test_exit_code_no_threshold_always_succeeds() -> None:
    from main import exit_code_for

    assert exit_code_for(_FakeResult(0.0), None) == 0


def test_exit_code_gates_on_min_accuracy() -> None:
    from main import exit_code_for

    assert exit_code_for(_FakeResult(0.5), 0.6) == 1
    assert exit_code_for(_FakeResult(0.6), 0.6) == 0
    assert exit_code_for(_FakeResult(0.9), 0.6) == 0


def test_exit_code_rejects_invalid_threshold() -> None:

    import pytest

    from main import exit_code_for

    for bad in (float("nan"), float("inf"), float("-inf"), -0.1, 1.5):
        with pytest.raises(ValueError, match="min_accuracy must be a finite value"):
            exit_code_for(_FakeResult(1.0), bad)


def test_cli_min_accuracy_gates_the_run() -> None:
    argv = ["--num-clients", "3", "--num-rounds", "3", "--local-epochs", "2", "--seed", "42"]
    assert cli_main(argv + ["--min-accuracy", "0.0"]) == 0
    assert cli_main(argv + ["--min-accuracy", "1.0"]) == 1


def test_load_baseline_accepts_partial_and_full(tmp_path: Path) -> None:
    from main import load_baseline

    p = tmp_path / "b.json"
    p.write_text(json.dumps({"final_accuracy": 0.8, "final_loss": 0.4}), encoding="utf-8")
    assert load_baseline(str(p)) == {"final_accuracy": 0.8, "final_loss": 0.4}

    p.write_text(json.dumps({"final_accuracy": 0.8}), encoding="utf-8")
    assert load_baseline(str(p)) == {"final_accuracy": 0.8}


def test_load_baseline_rejects_bad_payloads(tmp_path: Path) -> None:
    from main import load_baseline

    p = tmp_path / "b.json"
    p.write_text(json.dumps([1, 2]), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        load_baseline(str(p))

    p.write_text(json.dumps({}), encoding="utf-8")
    with pytest.raises(ValueError, match="at least one of final_accuracy, final_loss"):
        load_baseline(str(p))

    p.write_text(json.dumps({"accuracy": 0.8}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown baseline key"):
        load_baseline(str(p))

    p.write_text(json.dumps({"final_accuracy": "0.8"}), encoding="utf-8")
    with pytest.raises(ValueError, match="final_accuracy must be a finite number"):
        load_baseline(str(p))

    p.write_text(json.dumps({"final_accuracy": 1.5}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"final_accuracy must be \[0\.0, 1\.0\]"):
        load_baseline(str(p))

    p.write_text(json.dumps({"final_loss": -1.0}), encoding="utf-8")
    with pytest.raises(ValueError, match="final_loss must be >= 0.0"):
        load_baseline(str(p))

    with pytest.raises(FileNotFoundError):
        load_baseline(str(tmp_path / "missing.json"))


def test_baseline_regressions_detects_accuracy_drop_and_loss_rise() -> None:
    from main import baseline_regressions

    # Accuracy regressed (0.5 < 0.8 - 0.1); loss within tolerance (0.3 <= 0.4 + 0.1).
    regs = baseline_regressions(
        _FakeResult(0.5, 0.3), {"final_accuracy": 0.8, "final_loss": 0.4}, 0.1
    )
    assert len(regs) == 1 and "final_accuracy" in regs[0]

    # Loss regressed (0.6 > 0.4 + 0.1); accuracy within tolerance (0.85 >= 0.8 - 0.1).
    regs = baseline_regressions(
        _FakeResult(0.85, 0.6), {"final_accuracy": 0.8, "final_loss": 0.4}, 0.1
    )
    assert len(regs) == 1 and "final_loss" in regs[0]

    # Both regressed -> two lines.
    regs = baseline_regressions(
        _FakeResult(0.5, 0.6), {"final_accuracy": 0.8, "final_loss": 0.4}, 0.1
    )
    assert len(regs) == 2

    # Within tolerance on both.
    assert (
        baseline_regressions(
            _FakeResult(0.75, 0.45), {"final_accuracy": 0.8, "final_loss": 0.4}, 0.1
        )
        == []
    )


def test_baseline_regressions_only_checks_present_keys() -> None:
    from main import baseline_regressions

    # An accuracy-only baseline ignores loss entirely.
    assert baseline_regressions(_FakeResult(0.9, 99.0), {"final_accuracy": 0.8}, 0.0) == []


def test_baseline_regressions_rejects_bad_tolerance() -> None:
    from main import baseline_regressions

    for bad in (float("nan"), float("inf"), -0.1):
        with pytest.raises(ValueError, match="tolerance must be finite"):
            baseline_regressions(_FakeResult(1.0), {"final_accuracy": 0.5}, bad)


def test_cli_baseline_gates_the_run(tmp_path: Path) -> None:
    import csv

    argv = ["--num-clients", "3", "--num-rounds", "2", "--local-epochs", "1", "--seed", "42"]

    # Capture this configuration's real terminal loss.
    csv_path = tmp_path / "metrics.csv"
    assert cli_main(argv + ["--metrics-csv", str(csv_path)]) == 0
    with csv_path.open(encoding="utf-8") as fh:
        last = list(csv.DictReader(fh))[-1]
    loss = float(last["test_loss"])

    # A baseline at the accuracy floor cannot regress (accuracy is never < 0).
    floor = tmp_path / "floor.json"
    floor.write_text(json.dumps({"final_accuracy": 0.0}), encoding="utf-8")
    assert cli_main(argv + ["--baseline", str(floor)]) == 0

    # A loss baseline 0.5 below the achieved loss always regresses.
    tight_loss = tmp_path / "tight_loss.json"
    tight_loss.write_text(json.dumps({"final_loss": max(loss - 0.5, 0.0)}), encoding="utf-8")
    assert cli_main(argv + ["--baseline", str(tight_loss)]) == 1

    # A 0.5 tolerance forgives exactly that gap.
    assert cli_main(argv + ["--baseline", str(tight_loss), "--baseline-tolerance", "0.5"]) == 0


def test_cli_baseline_clean_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["--num-clients", "2", "--num-rounds", "2"]

    with pytest.raises(SystemExit) as excinfo:
        cli_main(argv + ["--baseline", str(tmp_path / "missing.json")])
    assert excinfo.value.code == 2
    assert "invalid --baseline" in capsys.readouterr().err

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"typo": 1.0}), encoding="utf-8")
    with pytest.raises(SystemExit) as excinfo:
        cli_main(argv + ["--baseline", str(bad)])
    assert excinfo.value.code == 2
    assert "unknown baseline key" in capsys.readouterr().err

    with pytest.raises(SystemExit) as excinfo:
        cli_main(argv + ["--baseline-tolerance", "-0.1"])
    assert excinfo.value.code == 2
    assert "baseline-tolerance" in capsys.readouterr().err


class TestConfigNonFiniteRejection:
    @pytest.mark.parametrize(
        "field",
        [
            "learning_rate",
            "momentum",
            "weight_decay",
            "alpha",
            "epsilon",
            "delta",
            "clip_norm",
            "test_size",
        ],
    )
    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_config_values_fail_fast(self, field: str, bad: float) -> None:
        from config import SimulationConfig

        with pytest.raises(ValueError, match=f"{field} must be finite"):
            SimulationConfig(**{field: bad})  # type: ignore[arg-type]

    def test_non_finite_epsilon_does_not_run_a_nan_simulation(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit) as excinfo:
            cli_main(["--num-clients", "2", "--num-rounds", "2", "--epsilon", "nan"])
        assert excinfo.value.code == 2
        assert "epsilon must be finite" in capsys.readouterr().err

    def test_invalid_min_accuracy_reports_clean_error_before_running(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit) as excinfo:
            cli_main(["--num-clients", "2", "--num-rounds", "2", "--min-accuracy", "2.0"])
        assert excinfo.value.code == 2
        assert "min-accuracy" in capsys.readouterr().err


class TestLabelSkewUtilities:
    def test_balanced_clients_have_zero_skew(self) -> None:
        counts = np.array([[10, 10], [10, 10]])
        assert compute_label_skew(counts) == pytest.approx(0.0)

    def test_fully_skewed_two_class_clients_skew_half(self) -> None:
        # Each client is point-mass on one class; global is uniform, so each
        # client's TV distance to the global distribution is 0.5.
        counts = np.array([[20, 0], [0, 20]])
        assert compute_label_skew(counts) == pytest.approx(0.5)

    def test_fully_skewed_three_class_clients_skew_two_thirds(self) -> None:
        counts = np.eye(3) * 10.0
        assert compute_label_skew(counts) == pytest.approx(2.0 / 3.0)

    def test_empty_client_rows_are_skipped(self) -> None:
        counts = np.array([[10, 10], [0, 0]])
        assert compute_label_skew(counts) == pytest.approx(0.0)

    def test_all_empty_clients_yield_zero(self) -> None:
        assert compute_label_skew(np.zeros((3, 4))) == 0.0

    def test_client_label_counts_shape_and_totals(self) -> None:
        splits = [
            (torch.zeros(5, 2), torch.tensor([0, 0, 1, 1, 1])),
            (torch.zeros(4, 2), torch.tensor([1, 1, 1, 1])),
        ]
        counts = compute_client_label_counts(splits, num_classes=2)
        assert counts.shape == (2, 2)
        assert counts[0].tolist() == [2, 3]
        assert counts[1].tolist() == [0, 4]

    def test_set_seed_makes_torch_and_numpy_reproducible(self) -> None:
        set_seed(123)
        a = torch.randn(3).tolist()
        b = np.random.rand(3).tolist()
        set_seed(123)
        assert torch.randn(3).tolist() == a
        assert np.random.rand(3).tolist() == b


def test_cli_exports_per_round_metrics_csv(tmp_path):
    from main import main as cli_main

    csv_path = tmp_path / "metrics.csv"
    assert (
        cli_main(
            [
                "--num-clients",
                "3",
                "--num-rounds",
                "2",
                "--local-epochs",
                "1",
                "--metrics-csv",
                str(csv_path),
            ]
        )
        == 0
    )
    rows = csv_path.read_text().strip().splitlines()
    assert rows[0].startswith("round_idx,test_accuracy,test_loss")
    assert len(rows) == 3


def test_cli_metrics_csv_write_failure_is_clean(tmp_path, capsys):
    from main import main as cli_main

    blocked = tmp_path / "a-directory"
    blocked.mkdir()
    code = cli_main(
        [
            "--num-clients",
            "3",
            "--num-rounds",
            "2",
            "--local-epochs",
            "1",
            "--metrics-csv",
            str(blocked),
        ]
    )
    assert code == 2
    assert "cannot write metrics CSV" in capsys.readouterr().err


def test_cli_exports_run_artifact_json(tmp_path):
    import json

    from main import main as cli_main

    out_path = tmp_path / "run.json"
    code = cli_main(
        [
            "--num-clients",
            "3",
            "--num-rounds",
            "2",
            "--local-epochs",
            "1",
            "--seed",
            "7",
            "--save-json",
            str(out_path),
        ]
    )
    assert code == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["seed"] == 7
    assert payload["config"]["num_clients"] == 3
    assert payload["config"]["num_rounds"] == 2
    assert len(payload["rounds"]) == 2
    assert "final_accuracy" in payload and "label_skew_tv" in payload
