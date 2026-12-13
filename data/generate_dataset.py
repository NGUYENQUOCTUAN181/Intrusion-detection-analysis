
"""
Synthetic Login Intrusion Dataset Generator
Version: 1.0
Random seed: 42
Total records: 10,000
"""

from pathlib import Path

import numpy as np
import pandas as pd


SEED = 42
TOTAL_RECORDS = 10_000
NORMAL_RECORDS = 7_000
ATTACK_RECORDS = 3_000

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = BASE_DIR / "raw" / "login_intrusion_dataset.csv"


def generate_normal(rng, count):
    total = rng.integers(1, 8, count)
    failed = np.array([
        rng.binomial(int(n), 0.12) for n in total
    ])
    successful = total - failed

    return pd.DataFrame({
        "total_attempts": total,
        "failed_attempts": failed,
        "successful_attempts": successful,
        "unique_accounts": rng.integers(1, 3, count),
        "label": 0,
        "attack_type": "Normal",
    })


def generate_brute_force(rng, count):
    total = rng.integers(12, 41, count)
    failed = np.array([
        rng.binomial(int(n), 0.9) for n in total
    ])
    successful = total - failed

    return pd.DataFrame({
        "total_attempts": total,
        "failed_attempts": failed,
        "successful_attempts": successful,
        "unique_accounts": rng.integers(1, 3, count),
        "label": 1,
        "attack_type": "Brute Force",
    })


def generate_password_spraying(rng, count):
    total = rng.integers(10, 31, count)
    failed = np.array([
        rng.binomial(int(n), 0.8) for n in total
    ])
    successful = total - failed

    return pd.DataFrame({
        "total_attempts": total,
        "failed_attempts": failed,
        "successful_attempts": successful,
        "unique_accounts": rng.integers(5, 16, count),
        "label": 1,
        "attack_type": "Password Spraying",
    })


def generate_abnormal(rng, count):
    total = rng.integers(8, 26, count)
    failed = np.array([
        rng.binomial(int(n), 0.25) for n in total
    ])
    successful = total - failed

    return pd.DataFrame({
        "total_attempts": total,
        "failed_attempts": failed,
        "successful_attempts": successful,
        "unique_accounts": rng.integers(1, 4, count),
        "label": 1,
        "attack_type": "Abnormal Login Behavior",
    })


def generate_dataset():
    rng = np.random.default_rng(SEED)

    normal = generate_normal(rng, NORMAL_RECORDS)
    brute_force = generate_brute_force(rng, 1_000)
    password_spraying = generate_password_spraying(rng, 1_000)
    abnormal = generate_abnormal(rng, 1_000)

    dataset = pd.concat(
        [normal, brute_force, password_spraying, abnormal],
        ignore_index=True,
    )

    # Add timestamps and source IP addresses.
    start_time = pd.Timestamp("2026-01-01 00:00:00")
    offsets = rng.integers(0, 60 * 24 * 90, len(dataset))

    dataset.insert(
        0,
        "timestamp",
        start_time + pd.to_timedelta(offsets, unit="m"),
    )

    dataset.insert(
        1,
        "source_ip",
        [
            f"192.0.2.{i}"
            for i in rng.integers(1, 255, len(dataset))
        ],
    )

    # Shuffle records deterministically.
    dataset = dataset.sample(
        frac=1,
        random_state=SEED,
    ).reset_index(drop=True)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(OUTPUT_FILE, index=False)

    print("DATASET GENERATED SUCCESSFULLY")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Total records: {len(dataset)}")
    print("\nClass distribution:")
    print(dataset["label"].value_counts().sort_index())
    print("\nAttack distribution:")
    print(dataset["attack_type"].value_counts())


if __name__ == "__main__":
    generate_dataset()
