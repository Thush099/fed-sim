"""Comprehensive test suite for fed-sim."""

import math
from pathlib import Path

import pytest
import torch

from config import SimulationConfig
from src.models import ClientUpdate, FederatedServer, TabularClassifier
from src.pipeline import FederatedLearningPipeline
from src.privacy import (
    PrivacyAccountant,
    compute_dp_noise_scale,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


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


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), -1.0, True, "1.0"])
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
        PrivacyAccountant(mechanism="gaussian", epsilon_per_round=1.0, delta_per_round=value)


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), float("-inf"), 0.0, -0.1, 1.5, True, "0.1"]
)
def test_privacy_accountant_rejects_invalid_slack_delta(value: object) -> None:
    with pytest.raises(ValueError, match=r"slack_delta must be finite and in \(0, 1\]"):
        PrivacyAccountant(mechanism="gaussian", epsilon_per_round=1.0, slack_delta=value)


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
    iid_drift = sum(r.mean_client_drift for r in iid_res.round_history) / len(iid_res.round_history)
    non_iid_disp = sum(r.mean_client_dispersion for r in non_iid_res.round_history) / len(
        non_iid_res.round_history
    )
    iid_disp = sum(r.mean_client_dispersion for r in iid_res.round_history) / len(
        iid_res.round_history
    )

    assert non_iid_drift > iid_drift
    assert non_iid_disp > iid_disp
