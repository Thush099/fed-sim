"""CLI entry point for the DP-FedAvg simulator."""

import argparse
import csv
import json
import logging
import math
import sys
from collections.abc import Sequence

from config import SimulationConfig
from src.pipeline import FederatedLearningPipeline, SimulationResult


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with sensible federated learning defaults."""
    parser = argparse.ArgumentParser(
        description="Federated Learning Simulator with Dirichlet non-IID splits & Differential Privacy"
    )
    parser.add_argument("--num-clients", type=int, default=5, help="Number of federated clients")
    parser.add_argument("--num-rounds", type=int, default=10, help="Number of communication rounds")
    parser.add_argument("--local-epochs", type=int, default=5, help="Local SGD epochs per round")
    parser.add_argument("--lr", type=float, default=0.15, help="Client SGD learning rate")
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Dirichlet concentration parameter (low=non-IID, high=IID)",
    )
    parser.add_argument(
        "--dp-mechanism",
        type=str,
        choices=["laplace", "gaussian", "none"],
        default="laplace",
        help="Differential privacy noise mechanism",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=2.0,
        help="Per-round differential privacy budget epsilon",
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=1e-5,
        help="Privacy failure probability delta (used by Gaussian mechanism)",
    )
    parser.add_argument(
        "--clip-norm",
        type=float,
        default=1.0,
        help="Per-client L2 update clipping threshold",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--min-accuracy",
        type=float,
        default=None,
        help=(
            "Exit non-zero when the final round's test accuracy is below this "
            "threshold in [0, 1], so the simulation can gate a CI job."
        ),
    )
    parser.add_argument(
        "--metrics-csv",
        type=str,
        default=None,
        help="Write one row per round of scalar training metrics to this CSV path",
    )
    parser.add_argument(
        "--save-json",
        type=str,
        default=None,
        help="Write reproducible run metadata and per-round metrics as JSON to this path",
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default=None,
        help=(
            "Path to a JSON file of saved terminal metrics (final_accuracy and/or "
            "final_loss) to gate against. Exit non-zero when the run regresses past "
            "these values (see --baseline-tolerance), so a CI job catches quality drops."
        ),
    )
    parser.add_argument(
        "--baseline-tolerance",
        type=float,
        default=0.0,
        help=(
            "Allowed drift past a --baseline value before it counts as a regression: "
            "final_accuracy may drop this far, final_loss may rise this far. Default 0.0."
        ),
    )
    return parser


def exit_code_for(result: "SimulationResult", min_accuracy: float | None) -> int:
    """Map a simulation result to a process exit code under an accuracy gate.

    Returns 0 when no threshold is given or the final accuracy meets it, and 1
    when the final round's test accuracy is below the threshold. The threshold
    must be a finite value in [0, 1]; anything else raises ``ValueError`` so a
    typo cannot silently disable gating.
    """
    if min_accuracy is None:
        return 0
    if not math.isfinite(min_accuracy) or not 0.0 <= min_accuracy <= 1.0:
        raise ValueError(
            "min_accuracy must be a finite value in [0, 1]; "
            f"got {min_accuracy!r}"
        )
    return 1 if result.final_accuracy < min_accuracy else 0


BASELINE_KEYS = ("final_accuracy", "final_loss")


def load_baseline(path: str) -> dict[str, float]:
    """Load saved terminal metrics from a JSON baseline file.

    The file must be a JSON object with at least one of ``final_accuracy`` in
    [0, 1] and ``final_loss`` >= 0 (finite reals). Unknown keys are rejected so a
    typo cannot silently weaken the gate, and an empty object is rejected so a
    gate can never check nothing. Raises ``ValueError`` (bad content) or
    ``OSError`` (unreadable file) with a clear message.
    """
    with open(path, encoding="utf-8") as fh:
        try:
            data = json.load(fh)
        except json.JSONDecodeError as exc:
            raise ValueError(f"baseline is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("baseline must be a JSON object")
    unknown = set(data) - set(BASELINE_KEYS)
    if unknown:
        raise ValueError(f"unknown baseline key(s): {', '.join(sorted(unknown))}")
    if not data:
        raise ValueError(
            "baseline must contain at least one of final_accuracy, final_loss"
        )
    bounds = {"final_accuracy": (0.0, 1.0), "final_loss": (0.0, None)}
    for key, (lo, hi) in bounds.items():
        if key not in data:
            continue
        value = data[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number; got {value!r}")
        if value < lo or (hi is not None and value > hi):
            span = f"[{lo}, {hi}]" if hi is not None else f">= {lo}"
            raise ValueError(f"{key} must be {span}; got {value!r}")
    return data


def baseline_regressions(
    result: "SimulationResult", baseline: dict[str, float], tolerance: float
) -> list[str]:
    """Return one human-readable string per metric that regressed past baseline.

    A regression is a final accuracy below ``baseline['final_accuracy'] - tolerance``
    or a final loss above ``baseline['final_loss'] + tolerance``. Only keys present
    in the baseline are checked. ``tolerance`` must be finite and non-negative.
    """
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError(f"tolerance must be finite and non-negative; got {tolerance!r}")
    regressions: list[str] = []
    if "final_accuracy" in baseline and result.final_accuracy < baseline["final_accuracy"] - tolerance:
        regressions.append(
            f"final_accuracy {result.final_accuracy:.4f} regressed below "
            f"baseline {baseline['final_accuracy']:.4f}"
        )
    if "final_loss" in baseline and result.final_loss > baseline["final_loss"] + tolerance:
        regressions.append(
            f"final_loss {result.final_loss:.4f} rose above "
            f"baseline {baseline['final_loss']:.4f}"
        )
    return regressions


METRICS_CSV_FIELDS = (
    "round_idx",
    "test_accuracy",
    "test_loss",
    "mean_client_drift",
    "max_client_drift",
    "mean_client_dispersion",
    "clipped_clients",
    "sensitivity",
    "cumulative_epsilon",
)


def write_metrics_csv(result: "SimulationResult", path: str) -> None:
    """Write one row per round of scalar training metrics to ``path``."""
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(METRICS_CSV_FIELDS)
        for m in result.round_history:
            writer.writerow(
                [
                    m.round_idx,
                    m.test_accuracy,
                    m.test_loss,
                    m.mean_client_drift,
                    m.max_client_drift,
                    m.mean_client_dispersion,
                    m.clipped_clients,
                    m.sensitivity,
                    m.privacy.cumulative_epsilon_composed,
                ]
            )


def write_metrics_json(result: "SimulationResult", path: str) -> None:
    """Write deterministic seed metadata, configuration, and per-round metrics to JSON."""
    payload = {
        "seed": result.config.seed,
        "config": {
            "num_clients": result.config.num_clients,
            "num_rounds": result.config.num_rounds,
            "local_epochs": result.config.local_epochs,
            "learning_rate": result.config.learning_rate,
            "alpha": result.config.alpha,
            "dp_mechanism": result.config.dp_mechanism,
            "epsilon": result.config.epsilon,
            "delta": result.config.delta,
            "clip_norm": result.config.clip_norm,
        },
        "label_skew_tv": result.dataset.label_skew_tv,
        "initial_accuracy": result.initial_accuracy,
        "final_accuracy": result.final_accuracy,
        "final_loss": result.final_loss,
        "rounds": [
            {
                "round_idx": m.round_idx,
                "test_accuracy": m.test_accuracy,
                "test_loss": m.test_loss,
                "mean_client_drift": m.mean_client_drift,
                "max_client_drift": m.max_client_drift,
                "mean_client_dispersion": m.mean_client_dispersion,
                "clipped_clients": m.clipped_clients,
                "sensitivity": m.sensitivity,
                "cumulative_epsilon": m.privacy.cumulative_epsilon_composed,
            }
            for m in result.round_history
        ],
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments, run the FL simulation, and print summary metrics."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.min_accuracy is not None and (
        not math.isfinite(args.min_accuracy) or not 0.0 <= args.min_accuracy <= 1.0
    ):
        parser.error(
            f"--min-accuracy must be a finite value in [0, 1]; got {args.min_accuracy!r}"
        )
    if not math.isfinite(args.baseline_tolerance) or args.baseline_tolerance < 0.0:
        parser.error(
            f"--baseline-tolerance must be a finite non-negative value; "
            f"got {args.baseline_tolerance!r}"
        )
    baseline = None
    if args.baseline is not None:
        try:
            baseline = load_baseline(args.baseline)
        except (OSError, ValueError) as exc:
            parser.error(f"invalid --baseline '{args.baseline}': {exc}")
    try:
        config = SimulationConfig(
            num_clients=args.num_clients,
            num_rounds=args.num_rounds,
            local_epochs=args.local_epochs,
            learning_rate=args.lr,
            alpha=args.alpha,
            dp_mechanism=args.dp_mechanism,
            epsilon=args.epsilon,
            delta=args.delta,
            clip_norm=args.clip_norm,
            seed=args.seed,
        )
    except ValueError as exc:
        parser.error(str(exc))
    pipeline = FederatedLearningPipeline(config)
    result = pipeline.run(verbose=True)

    if args.metrics_csv is not None:
        try:
            write_metrics_csv(result, args.metrics_csv)
        except OSError as exc:
            print(
                f"error: cannot write metrics CSV '{args.metrics_csv}': {exc}",
                file=sys.stderr,
            )
            return 2
        print(f"Per-round metrics written to {args.metrics_csv}")

    if args.save_json is not None:
        try:
            write_metrics_json(result, args.save_json)
        except OSError as exc:
            print(
                f"error: cannot write metrics JSON '{args.save_json}': {exc}",
                file=sys.stderr,
            )
            return 2
        print(f"Run artifact written to {args.save_json}")

    last = result.round_history[-1]
    print(
        f"\nSimulation Complete: round_1_acc={result.initial_accuracy:.4f} -> "
        f"round_{config.num_rounds}_acc={result.final_accuracy:.4f} "
        f"(loss={result.final_loss:.4f}, mean_drift={last.mean_client_drift:.4f}, "
        f"cum_eps={last.privacy.cumulative_epsilon_composed:.2f})"
    )
    regressions = (
        baseline_regressions(result, baseline, args.baseline_tolerance)
        if baseline is not None
        else []
    )
    for regression in regressions:
        print(f"REGRESSION: {regression}", file=sys.stderr)
    if regressions:
        return 1
    return exit_code_for(result, args.min_accuracy)


if __name__ == "__main__":
    raise SystemExit(main())
