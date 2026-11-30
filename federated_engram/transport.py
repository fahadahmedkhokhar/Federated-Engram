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

    def merge(self, previous: np.ndarray, contribution: np.ndarray) -> np.ndarray:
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
        merged = previous.copy()
        merged[updated] += step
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
