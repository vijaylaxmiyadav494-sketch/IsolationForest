"""Generate the example CSVs deterministically.   python scripts/make_examples.py

Each generator also returns ground-truth labels (1 = injected anomaly) so that
tuning_experiment.py can measure detection quality. Labels are NOT written to the CSVs.
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent.parent / "examples"


def _shuffle(frame: pd.DataFrame, labels: np.ndarray, rng) -> tuple[pd.DataFrame, np.ndarray]:
    order = rng.permutation(len(frame))
    return frame.iloc[order].reset_index(drop=True), labels[order]


def make_blobs(seed: int = 0):
    """Two Gaussian clusters plus 20 uniform outliers placed away from both."""
    rng = np.random.default_rng(seed)
    centres = np.array([[-3.0, -2.0], [3.0, 3.0]])
    clusters = np.vstack([rng.normal(centres[0], 0.9, (250, 2)), rng.normal(centres[1], 1.1, (230, 2))])
    outliers = []
    while len(outliers) < 20:
        point = rng.uniform(-9, 9, 2)
        if np.linalg.norm(centres - point, axis=1).min() > 4:
            outliers.append(point)
    frame = pd.DataFrame(np.vstack([clusters, outliers]), columns=["x", "y"])
    return _shuffle(frame, np.r_[np.zeros(480), np.ones(20)], rng)


def make_transactions(seed: int = 1):
    """Card transactions: 970 ordinary, 30 fraud (large, at night, far away, risky merchant)."""
    rng = np.random.default_rng(seed)
    n_ok, n_bad = 970, 30
    ok = pd.DataFrame({
        "amount": rng.lognormal(np.log(40), 0.8, n_ok),
        "hour": np.round(rng.normal(14, 4, n_ok)).astype(int) % 24,
        "distance_km": rng.exponential(8, n_ok),
        "merchant_risk": rng.beta(2, 8, n_ok),
        "txn_last_hour": rng.poisson(1, n_ok),
        "merchant_type": rng.choice(["grocery", "fuel", "online", "travel"], n_ok, p=[.4, .25, .25, .1]),
    })
    bad = pd.DataFrame({
        "amount": rng.lognormal(np.log(600), 0.6, n_bad),
        "hour": rng.integers(0, 6, n_bad),
        "distance_km": rng.uniform(200, 2000, n_bad),
        "merchant_risk": rng.beta(6, 3, n_bad),
        "txn_last_hour": rng.poisson(6, n_bad),
        "merchant_type": rng.choice(["online", "travel"], n_bad),
    })
    frame = pd.concat([ok, bad], ignore_index=True).round(2)
    return _shuffle(frame, np.r_[np.zeros(n_ok), np.ones(n_bad)], rng)


def make_sensors(seed: int = 2):
    """Factory sensor log in time order: vibration spikes, a temperature excursion, pressure drops."""
    rng = np.random.default_rng(seed)
    n = 800
    temperature = 70 + 3 * np.sin(2 * np.pi * np.arange(n) / 200) + rng.normal(0, 0.6, n)
    pressure = 101 + 0.4 * (temperature - 70) + rng.normal(0, 0.3, n)
    vibration = np.abs(rng.normal(0.5, 0.08, n))
    labels = np.zeros(n)

    spikes = rng.choice(n, 12, replace=False)
    vibration[spikes] += rng.uniform(0.6, 1.2, 12)
    temperature[600:616] += 8
    drops = rng.choice(np.arange(100, 500), 5, replace=False)
    pressure[drops] -= 3
    labels[np.r_[spikes, np.arange(600, 616), drops]] = 1

    pressure[rng.choice(n, 8, replace=False)] = np.nan  # missing readings (not anomalies)
    frame = pd.DataFrame({"temperature": temperature, "pressure": pressure, "vibration": vibration}).round(3)
    return frame, labels


GENERATORS = {"blobs_outliers": make_blobs, "transactions": make_transactions, "sensor_readings": make_sensors}

if __name__ == "__main__":
    OUT_DIR.mkdir(exist_ok=True)
    for name, make in GENERATORS.items():
        data, truth = make()
        data.to_csv(OUT_DIR / f"{name}.csv", index=False)
        print(f"{name}.csv: {len(data)} rows, {int(truth.sum())} injected anomalies")
