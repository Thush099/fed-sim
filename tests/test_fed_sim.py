"""Comprehensive test suite for fed-sim."""

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from config import SimulationConfig
from main import main as cli_main
from src.models import ClientUpdate, FederatedServer, TabularClassifier
from src.pipeline import FederatedLearningPipeline
from src.privacy import (
    PrivacyAccountant,
    add_dp_noise,
    clip_update_l2,
    compute_dp_noise_scale,
    tensor_dict_l2_norm,
)
from src.utils import (
    compute_client_label_counts,
    compute_label_skew,
    dirichlet_partition,
    generate_federated_dataset,
    set_seed,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_dirichlet_non_iid_vs_iid_skew() -> None:
    """Low Dirichlet alpha creates heavily skewed splits; high alpha approximates IID."""
    low_alpha_ds = generate_federated_dataset(num_clients=5, alpha=0.2, seed=42)
    high_alpha_ds = generate_federated_dataset(num_clients=5, alpha=100.0, seed=42)

    assert low_alpha_ds.label_skew_tv > high_alpha_ds.label_skew_tv
    assert low_alpha_ds.label_skew_tv > 0.30
    assert high_alpha_ds.label_skew_tv < 0.12

    # Verify shards are non-empty and partition all training samples disjointly.
    y = np.repeat(np.arange(4), 100)
    shards = dirichlet_partition(y, num_clients=5, alpha=0.2, seed=7)
    combined = np.concatenate(shards)
    assert len(combined) == len(y)
    assert len(np.unique(combined)) == len(y)
    assert all(len(shard) > 0 for shard in shards)


def test_l2_clipping_enforces_bound() -> None:
    """Per-client L2 norm clipping strictly bounds ||clipped_update||_2 <= clip_norm."""
    large_delta = {
        "layer1.weight": torch.full((16, 12), 2.5),
        "layer1.bias": torch.ones(16) * 1.5,
    }
    for clip_norm in (0.1, 0.5, 1.0):
        clipped, orig_norm, was_clipped = clip_update_l2(large_delta, clip_norm=clip_norm)
        clipped_norm = tensor_dict_l2_norm(clipped)
        assert was_clipped is True
        assert orig_norm > clip_norm
        assert clipped_norm <= clip_norm
        assert math.isclose(clipped_norm, clip_norm, rel_tol=1e-4)

    # Small delta below threshold must remain unclipped.
    small_delta = {"w": torch.full((4,), 0.1)}
    unclipped, small_norm, was_clipped = clip_update_l2(small_delta, clip_norm=1.0)
    assert was_clipped is False
    assert math.isclose(tensor_dict_l2_norm(unclipped), small_norm, rel_tol=1e-6)

    # Zero delta should not produce NaNs.
    zero_delta = {"w": torch.zeros((4, 4))}
    z_clipped, z_norm, z_flag = clip_update_l2(zero_delta, clip_norm=1.0)
    assert z_flag is False
    assert z_norm == 0.0
    assert torch.all(z_clipped["w"] == 0.0)


@pytest.mark.parametrize("mechanism", ["laplace", "gaussian"])
def test_smaller_epsilon_yields_larger_dp_perturbation(mechanism: str) -> None:
    """Verify exact inverse scaling with epsilon for both Laplace and Gaussian DP."""
    sensitivity = 0.25
    delta = 1e-5
    base = {"w": torch.zeros(500, dtype=torch.float32)}

    scale_small_eps = compute_dp_noise_scale(mechanism, sensitivity, epsilon=0.5, delta=delta)
    scale_large_eps = compute_dp_noise_scale(mechanism, sensitivity, epsilon=5.0, delta=delta)
    assert scale_small_eps > scale_large_eps
    assert math.isclose(scale_small_eps / scale_large_eps, 10.0, rel_tol=1e-6)

    if mechanism == "laplace":
        assert math.isclose(scale_small_eps, sensitivity / 0.5, rel_tol=1e-6)
    else:
        expected = sensitivity * math.sqrt(2.0 * math.log(1.25 / delta)) / 0.5
        assert math.isclose(scale_small_eps, expected, rel_tol=1e-6)

    gen_small = torch.Generator().manual_seed(123)
    gen_large = torch.Generator().manual_seed(123)
    _, _, norm_small_eps = add_dp_noise(
        base, mechanism=mechanism, sensitivity=sensitivity, epsilon=0.5, delta=delta, generator=gen_small
    )
    _, _, norm_large_eps = add_dp_noise(
        base, mechanism=mechanism, sensitivity=sensitivity, epsilon=5.0, delta=delta, generator=gen_large
    )
    assert norm_small_eps > norm_large_eps


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), float("-inf"), True, "1.0"]
)
def test_compute_dp_noise_scale_rejects_invalid_sensitivity(value: object) -> None:
    with pytest.raises(ValueError, match="sensitivity must be a finite non-negative real"):
        compute_dp_noise_scale("laplace", sensitivity=value, epsilon=1.0)


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), float("-inf"), 0.0, -1.0, True, "1.0"]
)
def test_compute_dp_noise_scale_rejects_invalid_epsilon(value: object) -> None:
    with pytest.raises(ValueError, match="epsilon must be a finite positive real"):
        compute_dp_noise_scale("laplace", sensitivity=1.0, epsilon=value)


@pytest.mark.parametrize("mechanism", ["laplace", "gaussian"])
def test_add_dp_noise_rejects_non_finite_epsilon(mechanism: str) -> None:
    """A non-finite epsilon must not silently disable or corrupt DP noise."""
    delta = {"w": torch.zeros(4)}
    for epsilon in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="epsilon must be a finite positive real"):
            add_dp_noise(delta, mechanism=mechanism, sensitivity=1.0, epsilon=epsilon)


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), float("-inf"), 0.0, -1.0, True, "1.0"]
)
def test_clip_update_l2_rejects_invalid_clip_norm(value: object) -> None:
    with pytest.raises(ValueError, match="clip_norm must be a finite positive real"):
        clip_update_l2({"w": torch.ones(4)}, clip_norm=value)


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), float("-inf"), 0.0, -1.0, True, "0.5"]
)
def test_dirichlet_partition_rejects_invalid_alpha(value: object) -> None:
    with pytest.raises(ValueError, match="alpha must be a finite positive real"):
        dirichlet_partition(np.array([0, 1] * 20), num_clients=2, alpha=value)


def test_dirichlet_partition_accepts_numpy_float_alpha() -> None:
    shards = dirichlet_partition(
        np.array([0, 1] * 20), num_clients=2, alpha=np.float32(0.5), seed=3
    )
    assert sum(len(shard) for shard in shards) == 40


def test_global_accuracy_improves_and_weights_broadcast() -> None:
    """Global model accuracy strictly improves over rounds and server broadcasts weights."""
    config = SimulationConfig(
        num_clients=4,
        num_rounds=6,
        alpha=0.5,
        dp_mechanism="laplace",
        epsilon=50.0,
        clip_norm=1.0,
        seed=42,
    )
    pipeline = FederatedLearningPipeline(config)
    result = pipeline.run(verbose=False)

    assert len(result.round_history) == 6
    assert result.final_accuracy > result.initial_accuracy
    assert result.final_accuracy > 0.70

    # After final broadcast, all clients must match the global server model exactly.
    global_state = pipeline.server.global_model.state_dict()
    for client in pipeline.clients:
        local_state = client.model.state_dict()
        for key, g_tensor in global_state.items():
            assert torch.allclose(local_state[key], g_tensor)


@pytest.mark.parametrize(
    ("mechanism", "expected_sensitivity"),
    [
        ("laplace", math.sqrt(12.0)),
        ("gaussian", 1.0),
    ],
)
def test_server_uses_mechanism_specific_replacement_sensitivity(
    mechanism: str, expected_sensitivity: float
) -> None:
    model = TabularClassifier(input_dim=2, hidden_dim=2, num_classes=2)
    state = model.state_dict()
    zero_delta = {key: torch.zeros_like(value) for key, value in state.items()}
    updates = [
        ClientUpdate(
            client_id=client_id,
            num_samples=10,
            delta={key: value.clone() for key, value in zero_delta.items()},
            local_state={key: value.clone() for key, value in state.items()},
            pre_clip_drift_l2=0.0,
            train_loss=0.0,
            train_accuracy=0.0,
        )
        for client_id in range(2)
    ]
    server = FederatedServer(
        global_model=model,
        X_test=torch.zeros((2, 2)),
        y_test=torch.zeros(2, dtype=torch.long),
        dp_mechanism=mechanism,
        epsilon=2.0,
        delta=1e-5,
        clip_norm=1.0,
    )

    metrics = server.aggregate_and_update(updates)

    assert metrics.sensitivity == pytest.approx(expected_sensitivity)
    expected_scale = compute_dp_noise_scale(
        mechanism,
        sensitivity=expected_sensitivity,
        epsilon=2.0,
        delta=1e-5,
    )
    assert metrics.noise_scale == pytest.approx(expected_scale)
    assert metrics.privacy.sensitivity == pytest.approx(expected_sensitivity)


def test_server_rejects_nonfinite_client_sample_counts_before_mutating_round_state() -> None:
    model = TabularClassifier(input_dim=2, hidden_dim=2, num_classes=2)
    state = model.state_dict()
    delta = {key: torch.zeros_like(value) for key, value in state.items()}
    update = ClientUpdate(
        client_id=3,
        num_samples=float("nan"),  # type: ignore[arg-type]
        delta=delta,
        local_state=state,
        pre_clip_drift_l2=0.0,
        train_loss=0.0,
        train_accuracy=0.0,
    )
    server = FederatedServer(
        global_model=model,
        X_test=torch.zeros((2, 2)),
        y_test=torch.zeros(2, dtype=torch.long),
        dp_mechanism="none",
    )

    with pytest.raises(ValueError, match="num_samples must be positive and finite"):
        server.aggregate_and_update([update])

    assert server.round_idx == 0
    assert server.privacy_accountant.rounds_completed == 0


def test_server_rejects_duplicate_client_ids_before_mutating_round_state() -> None:
    model = TabularClassifier(input_dim=2, hidden_dim=2, num_classes=2)
    state = model.state_dict()
    delta = {key: torch.zeros_like(value) for key, value in state.items()}
    update = ClientUpdate(
        client_id=3,
        num_samples=5,
        delta=delta,
        local_state=state,
        pre_clip_drift_l2=0.0,
        train_loss=0.0,
        train_accuracy=0.0,
    )
    server = FederatedServer(
        global_model=model,
        X_test=torch.zeros((2, 2)),
        y_test=torch.zeros(2, dtype=torch.long),
        dp_mechanism="none",
    )

    with pytest.raises(ValueError, match="client_id values must be unique"):
        server.aggregate_and_update([update, update])

    assert server.round_idx == 0
    assert server.privacy_accountant.rounds_completed == 0


def test_server_rejects_nonpositive_client_sample_counts_before_mutating_round_state() -> None:
    model = TabularClassifier(input_dim=2, hidden_dim=2, num_classes=2)
    state = model.state_dict()
    delta = {key: torch.zeros_like(value) for key, value in state.items()}
    updates = [
        ClientUpdate(
            client_id=client_id,
            num_samples=num_samples,
            delta={key: value.clone() for key, value in delta.items()},
            local_state={key: value.clone() for key, value in state.items()},
            pre_clip_drift_l2=0.0,
            train_loss=0.0,
            train_accuracy=0.0,
        )
        for client_id, num_samples in enumerate((0, 10))
    ]
    server = FederatedServer(
        global_model=model,
        X_test=torch.zeros((2, 2)),
        y_test=torch.zeros(2, dtype=torch.long),
        dp_mechanism="none",
    )

    with pytest.raises(ValueError, match="num_samples must be positive and finite"):
        server.aggregate_and_update(updates)

    assert server.round_idx == 0
    assert server.privacy_accountant.rounds_completed == 0


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("missing_key", "delta keys must match global model state"),
        ("wrong_shape", "delta tensor shape mismatch"),
        ("non_finite", "delta tensors must contain only finite values"),
    ],
)
def test_server_rejects_malformed_client_delta_before_state_mutation(
    mutation: str, message: str
) -> None:
    model = TabularClassifier(input_dim=2, hidden_dim=2, num_classes=2)
    state = model.state_dict()
    delta = {key: torch.zeros_like(value) for key, value in state.items()}
    if mutation == "missing_key":
        delta.pop(next(iter(delta)))
    elif mutation == "wrong_shape":
        key = next(iter(delta))
        delta[key] = torch.zeros((1,), dtype=delta[key].dtype)
    else:
        key = next(iter(delta))
        delta[key].view(-1)[0] = float("nan")

    update = ClientUpdate(
        client_id=0,
        num_samples=5,
        delta=delta,
        local_state=state,
        pre_clip_drift_l2=0.0,
        train_loss=0.0,
        train_accuracy=0.0,
    )
    server = FederatedServer(
        global_model=model,
        X_test=torch.zeros((2, 2)),
        y_test=torch.zeros(2, dtype=torch.long),
        dp_mechanism="none",
    )
    state_before = {key: value.clone() for key, value in model.state_dict().items()}

    with pytest.raises(ValueError, match=message):
        server.aggregate_and_update([update])

    assert server.round_idx == 0
    assert server.privacy_accountant.rounds_completed == 0
    for key, value in model.state_dict().items():
        assert torch.equal(value, state_before[key])


def test_gaussian_dp_and_privacy_accountant() -> None:
    """Verify Gaussian DP mode converges under sufficient client count and tracks budget."""
    config = SimulationConfig(
        num_clients=10,
        num_rounds=6,
        alpha=0.5,
        dp_mechanism="gaussian",
        epsilon=3.0,
        delta=1e-4,
        clip_norm=1.0,
        seed=42,
    )
    pipeline = FederatedLearningPipeline(config)
    result = pipeline.run(verbose=False)
    assert result.final_accuracy > result.initial_accuracy

    last_privacy = result.round_history[-1].privacy
    assert last_privacy.cumulative_epsilon_basic == pytest.approx(18.0)
    assert last_privacy.cumulative_delta > 0.0

    # Direct PrivacyAccountant check
    accountant = PrivacyAccountant(mechanism="laplace", epsilon_per_round=1.5)
    rec1 = accountant.step(round_idx=1, sensitivity=0.2, noise_scale=0.2 / 1.5)
    rec2 = accountant.step(round_idx=2, sensitivity=0.2, noise_scale=0.2 / 1.5)
    assert rec1.cumulative_epsilon_basic == pytest.approx(1.5)
    assert rec2.cumulative_epsilon_basic == pytest.approx(3.0)


@pytest.mark.parametrize("mechanism", ["lapce", "Laplace", "", "none ", 5, None])
def test_privacy_accountant_rejects_unknown_mechanism(mechanism: object) -> None:
    """A typo'd mechanism must not silently account as Laplace."""
    with pytest.raises(ValueError, match="mechanism must be one of"):
        PrivacyAccountant(mechanism=mechanism, epsilon_per_round=1.0)


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), float("-inf"), -1.0, True, "1.0"]
)
def test_privacy_accountant_rejects_invalid_epsilon_per_round(value: object) -> None:
    with pytest.raises(ValueError, match="epsilon_per_round must be a finite"):
        PrivacyAccountant(mechanism="laplace", epsilon_per_round=value)


def test_privacy_accountant_rejects_zero_epsilon_for_real_mechanisms() -> None:
    with pytest.raises(ValueError, match="epsilon_per_round must be a finite positive real"):
        PrivacyAccountant(mechanism="laplace", epsilon_per_round=0.0)
    # 'none' releases no noise, so a zero budget is meaningful there.
    accountant = PrivacyAccountant(mechanism="none", epsilon_per_round=0.0)
    assert accountant.cumulative_epsilon_basic == 0.0


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), float("-inf"), -0.1, 1.0, True, "0.1"]
)
def test_privacy_accountant_rejects_invalid_delta_per_round(value: object) -> None:
    with pytest.raises(ValueError, match=r"delta_per_round must be finite and in \[0, 1\)"):
        PrivacyAccountant(
            mechanism="gaussian", epsilon_per_round=1.0, delta_per_round=value
        )


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), float("-inf"), 0.0, -0.1, 1.5, True, "0.1"]
)
def test_privacy_accountant_rejects_invalid_slack_delta(value: object) -> None:
    with pytest.raises(ValueError, match=r"slack_delta must be finite and in \(0, 1\]"):
        PrivacyAccountant(
            mechanism="gaussian", epsilon_per_round=1.0, slack_delta=value
        )


def test_privacy_accountant_composed_bound_handles_large_epsilon() -> None:
    """Advanced composition must not overflow; the basic bound takes over."""
    accountant = PrivacyAccountant(mechanism="gaussian", epsilon_per_round=800.0)
    accountant.step(round_idx=1, sensitivity=1.0, noise_scale=0.5)
    assert accountant.cumulative_epsilon_composed == pytest.approx(800.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sensitivity": float("nan"), "noise_scale": 0.5},
        {"sensitivity": 1.0, "noise_scale": float("inf")},
        {"sensitivity": -1.0, "noise_scale": 0.5},
    ],
)
def test_privacy_accountant_step_rejects_invalid_noise_inputs(kwargs: dict) -> None:
    accountant = PrivacyAccountant(mechanism="laplace", epsilon_per_round=1.0)
    with pytest.raises(ValueError, match="must be a finite non-negative real"):
        accountant.step(round_idx=1, **kwargs)


def test_low_dirichlet_alpha_induces_higher_client_drift() -> None:
    """Non-IID partitioning (alpha=0.2) produces higher client parameter drift than IID (alpha=100.0)."""
    non_iid_cfg = SimulationConfig(
        num_clients=5,
        num_rounds=6,
        alpha=0.2,
        dp_mechanism="laplace",
        epsilon=2.0,
        clip_norm=1.0,
        seed=42,
    )
    iid_cfg = SimulationConfig(
        num_clients=5,
        num_rounds=6,
        alpha=100.0,
        dp_mechanism="laplace",
        epsilon=2.0,
        clip_norm=1.0,
        seed=42,
    )

    non_iid_res = FederatedLearningPipeline(non_iid_cfg).run(verbose=False)
    iid_res = FederatedLearningPipeline(iid_cfg).run(verbose=False)

    non_iid_drift = sum(r.mean_client_drift for r in non_iid_res.round_history) / len(
        non_iid_res.round_history
    )
    iid_drift = sum(r.mean_client_drift for r in iid_res.round_history) / len(
        iid_res.round_history
    )
    non_iid_disp = sum(r.mean_client_dispersion for r in non_iid_res.round_history) / len(
        non_iid_res.round_history
    )
    iid_disp = sum(r.mean_client_dispersion for r in iid_res.round_history) / len(
        iid_res.round_history
    )

    assert non_iid_drift > iid_drift
    assert non_iid_disp > iid_disp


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
def test_config_rejects_invalid_dataset_shape(
    overrides: dict[str, object], message: str
) -> None:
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
    regs = baseline_regressions(_FakeResult(0.5, 0.3), {"final_accuracy": 0.8, "final_loss": 0.4}, 0.1)
    assert len(regs) == 1 and "final_accuracy" in regs[0]

    # Loss regressed (0.6 > 0.4 + 0.1); accuracy within tolerance (0.85 >= 0.8 - 0.1).
    regs = baseline_regressions(_FakeResult(0.85, 0.6), {"final_accuracy": 0.8, "final_loss": 0.4}, 0.1)
    assert len(regs) == 1 and "final_loss" in regs[0]

    # Both regressed -> two lines.
    regs = baseline_regressions(_FakeResult(0.5, 0.6), {"final_accuracy": 0.8, "final_loss": 0.4}, 0.1)
    assert len(regs) == 2

    # Within tolerance on both.
    assert baseline_regressions(_FakeResult(0.75, 0.45), {"final_accuracy": 0.8, "final_loss": 0.4}, 0.1) == []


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
        ["learning_rate", "momentum", "weight_decay", "alpha", "epsilon", "delta", "clip_norm", "test_size"],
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
                "--num-clients", "3", "--num-rounds", "2", "--local-epochs", "1",
                "--metrics-csv", str(csv_path),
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
            "--num-clients", "3", "--num-rounds", "2", "--local-epochs", "1",
            "--metrics-csv", str(blocked),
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
            "--num-clients", "3", "--num-rounds", "2", "--local-epochs", "1",
            "--seed", "7", "--save-json", str(out_path),
        ]
    )
    assert code == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["seed"] == 7
    assert payload["config"]["num_clients"] == 3
    assert payload["config"]["num_rounds"] == 2
    assert len(payload["rounds"]) == 2
    assert "final_accuracy" in payload and "label_skew_tv" in payload
