"""Comprehensive test suite for fed-sim."""

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from config import SimulationConfig
from src.pipeline import FederatedLearningPipeline
from src.privacy import (
    add_dp_noise,
    clip_update_l2,
    compute_dp_noise_scale,
    tensor_dict_l2_norm,
)
from src.utils import (
    dirichlet_partition,
    generate_federated_dataset,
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
        base,
        mechanism=mechanism,
        sensitivity=sensitivity,
        epsilon=0.5,
        delta=delta,
        generator=gen_small,
    )
    _, _, norm_large_eps = add_dp_noise(
        base,
        mechanism=mechanism,
        sensitivity=sensitivity,
        epsilon=5.0,
        delta=delta,
        generator=gen_large,
    )
    assert norm_small_eps > norm_large_eps


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), True, "1.0"])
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
