"""Fixed-shape contributions for Flower SecAgg+."""

import math
import secrets
from argparse import ArgumentParser
from dataclasses import dataclass

import numpy as np


def gaussian_epsilon(rounds: int, noise_multiplier: float, delta: float) -> float:
    """Ideal Gaussian bound with no amplification from client sampling."""
    if rounds < 1 or not 0 < delta < 1 or not math.isfinite(noise_multiplier) or noise_multiplier <= 0:
        raise ValueError("Positive rounds and noise multiplier and a delta in (0, 1) are required")
    rho = rounds / (2 * noise_multiplier**2)
    return rho + 2 * math.sqrt(rho * math.log(1 / delta))


@dataclass(frozen=True)
class UpdateGate:
    row_clip: float
    max_examples: int
    noise_multiplier: float
    min_noisy_weight: float

    def __post_init__(self) -> None:
        if (
            not all(map(math.isfinite, (self.row_clip, self.noise_multiplier, self.min_noisy_weight)))
            or self.row_clip <= 0
            or self.max_examples < 1
            or self.noise_multiplier < 0
            or self.min_noisy_weight <= 0
        ):
            raise ValueError("Invalid update-gate configuration")

    @classmethod
    def from_run(cls, values) -> "UpdateGate":
        return cls(*(values[key] for key in (
            "row-clip", "max-examples", "noise-multiplier", "min-noisy-weight"
        )))

    def pack(
        self, delta: np.ndarray, active: np.ndarray, examples: int
    ) -> np.ndarray:
        if active.shape != delta.shape[:-1] or not 0 <= examples <= self.max_examples:
            raise ValueError("Contribution exceeds public shape or example bound")
        result = np.zeros((*active.shape, delta.shape[-1] + 1), dtype=np.float64)
        rows = delta[active].astype(np.float64)
        if not np.isfinite(rows).all():
            raise ValueError("Non-finite shared-memory update")
        norms = np.linalg.norm(rows, axis=-1, keepdims=True)
        rows *= self.row_clip / np.maximum(norms, self.row_clip)
        weight = examples / self.max_examples
        result[active] = np.column_stack((weight * rows, np.full(len(rows), weight)))
        if self.noise_multiplier:
            # Replacement sensitivity includes both row deltas and membership weights.
            rng = secrets.SystemRandom()
            sigma = self._sigma(active.size)
            noise = np.fromiter(
                (rng.gauss(0, sigma) for _ in range(result.size)),
                dtype=np.float64,
                count=result.size,
            )
            result += noise.reshape(result.shape)
        return result.astype(np.float32)

    def _sigma(self, slots: int) -> float:
        return self.noise_multiplier * 2 * math.sqrt(slots * (self.row_clip**2 + 1))

    def clipping_range(self, slots: int) -> float:
        return max(self.row_clip, 1.0) + 8 * self._sigma(slots)

    def mean_step(self, previous: np.ndarray, contribution: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Rows with enough aggregate weight, and their clipped sample-weighted mean deltas."""
        if contribution.shape != (*previous.shape[:-1], previous.shape[-1] + 1):
            raise ValueError("Invalid aggregate shape")
        if not np.isfinite(contribution).all():
            raise ValueError("Non-finite aggregate")
        weights = contribution[..., -1]
        floor = self.min_noisy_weight if self.noise_multiplier else 0.5 / self.max_examples
        updated = weights >= floor
        step = contribution[..., :-1][updated] / weights[updated, None]
        norms = np.linalg.norm(step, axis=-1, keepdims=True)
        step *= self.row_clip / np.maximum(norms, self.row_clip)
        return updated, step

    def merge(self, previous: np.ndarray, contribution: np.ndarray) -> np.ndarray:
        updated, step = self.mean_step(previous, contribution)
        merged = previous.copy()
        merged[updated] += step
        return merged


AGGREGATIONS = ("fedavg", "fedadam", "fedyogi")


class ServerOptimizer:
    """Apply the securely aggregated row update to the shared table.

    fedavg adds the sample-weighted mean delta. fedadam and fedyogi (Reddi et al., 2021,
    Adaptive Federated Optimization) treat that mean delta as a pseudo-gradient with per-row
    server moments. Only rows that received an update change, including their moments, so
    rarely addressed rows are not decayed by rounds in which no client used them. All three
    need only the aggregate sum, so they remain compatible with SecAgg+.
    """

    def __init__(self, gate: UpdateGate, method: str, shape: tuple[int, ...], *, lr: float = 0.01,
                 beta1: float = 0.9, beta2: float = 0.99, tau: float = 1e-3):
        if method not in AGGREGATIONS:
            raise ValueError(f"Unknown aggregation {method!r}; choose from {AGGREGATIONS}")
        if not (lr > 0 and 0 <= beta1 < 1 and 0 <= beta2 < 1 and tau > 0):
            raise ValueError("Invalid server optimizer settings")
        self.gate, self.method = gate, method
        self.lr, self.beta1, self.beta2, self.tau = lr, beta1, beta2, tau
        self.first = np.zeros(shape, dtype=np.float64)
        self.second = np.full(shape, tau**2, dtype=np.float64)

    @classmethod
    def from_run(cls, values, gate: UpdateGate, shape: tuple[int, ...]) -> "ServerOptimizer":
        return cls(gate, values.get("aggregation", "fedavg"), shape,
                   lr=values.get("server-lr", 0.01), beta1=values.get("server-beta1", 0.9),
                   beta2=values.get("server-beta2", 0.99), tau=values.get("server-tau", 1e-3))

    def merge(self, previous: np.ndarray, contribution: np.ndarray) -> np.ndarray:
        if self.method == "fedavg":
            return self.gate.merge(previous, contribution)
        updated, step = self.gate.mean_step(previous, contribution)
        first = self.beta1 * self.first[updated] + (1 - self.beta1) * step
        square = step**2
        second = self.second[updated]
        if self.method == "fedadam":
            second = self.beta2 * second + (1 - self.beta2) * square
        else:
            second = second - (1 - self.beta2) * square * np.sign(second - square)
        self.first[updated], self.second[updated] = first, second
        merged = previous.copy()
        merged[updated] += (self.lr * first / (np.sqrt(second) + self.tau)).astype(previous.dtype)
        return merged


def main() -> None:
    parser = ArgumentParser(description="Report the ideal Gaussian composition bound")
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--noise-multiplier", type=float, required=True)
    parser.add_argument("--delta", type=float, required=True)
    args = parser.parse_args()
    print(gaussian_epsilon(args.rounds, args.noise_multiplier, args.delta))


if __name__ == "__main__":
    main()
