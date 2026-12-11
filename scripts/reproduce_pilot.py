"""Reproduce the K13 MovieLens pilot recovered from the 23 November chat.

Source: Codex chat 01a204b6-179f-7081-ac83-ea3b466b63a5,
turn 01a2085f-dfd9-7e81-b0e4-584db371da77, function run_pilot.
Only file handling and verification are new; sampling and calculations are preserved.
"""

import argparse
import csv
import hashlib
import io
import json
import platform
import time
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
RATINGS_SHA256 = "506d64ca44484487c11dc2d9a28de5c54948213e6b96285e298afe28d6ea4e0f"
DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


def get_ratings(path):
    # Data stay local: MovieLens does not permit unrestricted redistribution.
    if not path.exists():
        response = requests.get(DATA_URL, timeout=60)
        response.raise_for_status()
        with ZipFile(io.BytesIO(response.content)) as archive:
            data = archive.read("ml-1m/ratings.dat")
        if hashlib.sha256(data).hexdigest() != RATINGS_SHA256:
            raise ValueError("Downloaded ratings.dat differs from the original pilot")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path


def load_project_population(ratings):
    if hashlib.sha256(ratings.read_bytes()).hexdigest() != RATINGS_SHA256:
        raise ValueError("ratings.dat SHA-256 differs from the original pilot")
    history = defaultdict(list)
    popularity = Counter()
    with ratings.open(encoding="ascii") as stream:
        for row in stream:
            user_id, movie_id, rating, _ = map(int, row.split("::"))
            history[user_id].append((movie_id, rating >= 4))
            popularity[movie_id] += 1
    assert (len(history), sum(popularity.values())) == (6040, 1_000_209)

    eligible = sorted(user for user, movies in history.items() if len(movies) >= 20)
    rng = np.random.default_rng(13)
    selected = rng.choice(eligible, size=500, replace=False)
    probabilities = []
    for user in selected:
        ranked = sorted(history[user], key=lambda item: (-popularity[item[0]], item[0]))
        top_count = (len(ranked) + 4) // 5
        top_success = sum(success for _, success in ranked[:top_count])
        remaining_success = sum(success for _, success in ranked[top_count:])
        probabilities.append(
            (top_success, top_count - top_success,
             remaining_success, len(ranked) - top_count - remaining_success)
        )
    frequencies = np.array(probabilities, dtype=np.float64)
    uniform_policy = frequencies / frequencies.sum(axis=1, keepdims=True)
    assert np.allclose(uniform_policy.sum(axis=1), 1.0)
    return uniform_policy, rng


def run_pilot(ratings):
    target, rng = load_project_population(ratings)
    n_logs = 100
    n_shows = 10_000
    success = np.array([1, 0, 1, 0])
    reference = float((target @ success).mean())
    popular = target[:, :2].sum(axis=1, keepdims=True)
    assert np.all((0 < popular) & (popular < 1))
    rows = []
    for alpha in (0.0, 0.5, 0.9):
        propensity = np.concatenate(
            (np.broadcast_to(1 - alpha + alpha / popular, (len(target), 2)),
             np.full((len(target), 2), 1 - alpha)),
            axis=1,
        )
        logging = target * propensity
        distribution = (logging / len(target)).ravel()
        counts = rng.multinomial(n_shows, distribution, size=n_logs)
        weights = (1 / propensity).ravel()
        success_mask = np.broadcast_to(success, target.shape).ravel()
        total_weight = counts @ weights
        naive = (counts @ success_mask) / n_shows
        wis = (counts @ (weights * success_mask)) / total_weight
        ess = total_weight**2 / (counts @ (weights**2))
        assert counts.shape == (n_logs, 2_000)
        assert np.all(counts.sum(axis=1) == n_shows)
        assert np.all((0 <= wis) & (wis <= 1))
        assert np.all((ess > 0) & (ess <= n_shows + 1e-8))
        if alpha == 0:
            assert np.array_equal(naive, wis)
            assert np.allclose(ess, n_shows)

        def metrics(estimate):
            error = (estimate - reference) * 100
            return float(np.abs(error).mean()), float(error.mean())

        naive_mae, naive_bias = metrics(naive)
        wis_mae, wis_bias = metrics(wis)
        metrics_for_csv = [
            ("mean_ess_fraction", float(ess.mean() / n_shows),
             f"Средний ESS равен {ess.mean():.0f} из 10 000 показов в журнале."),
            ("naive_mae_pp", naive_mae, "Средняя абсолютная ошибка наивной оценки в п. п."),
            ("naive_bias_pp", naive_bias, "Средняя знаковая ошибка наивной оценки в п. п."),
            ("wis_mae_pp", wis_mae, "Средняя абсолютная ошибка WIS в п. п."),
            ("wis_bias_pp", wis_bias, "Средняя знаковая ошибка WIS в п. п."),
        ]
        for metric, value, interpretation in metrics_for_csv:
            rows.append({
                "probe": f"ope_alpha_{alpha:g}", "n": n_logs,
                "metric": metric, "value": f"{value:.8f}", "interpretation": interpretation,
            })
        print(f"alpha={alpha:g}: naive MAE={naive_mae:.8f}, WIS MAE={wis_mae:.8f}")
    return rows, reference


def verify(rows, expected_path):
    with expected_path.open(encoding="utf-8-sig", newline="") as stream:
        expected = list(csv.DictReader(stream))
    actual_index = {(r["probe"], r["metric"]): r for r in rows}
    expected_index = {(r["probe"], r["metric"]): r for r in expected}
    assert len(actual_index) == len(rows) == 15
    assert len(expected_index) == len(expected) == 15
    assert actual_index.keys() == expected_index.keys()
    differences = []
    for key, actual in actual_index.items():
        old = expected_index[key]
        assert int(actual["n"]) == int(old["n"])
        delta = abs(float(actual["value"]) - float(old["value"]))
        differences.append(delta)
        if delta > 5e-9:
            raise AssertionError(f"{key}: recovered={actual['value']}, historical={old['value']}")
    return max(differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", type=Path, default=ROOT / "data/ml-1m/ratings.dat")
    parser.add_argument("--expected", type=Path, default=ROOT / "audit/probe_results.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results/pilot_reproduction")
    args = parser.parse_args()
    started = time.perf_counter()
    ratings = get_ratings(args.ratings)
    rows, reference = run_pilot(ratings)
    # Verify against the historical file; never overwrite it with regenerated values.
    max_difference = verify(rows, args.expected)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "probe_results.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "verified_metrics": len(rows), "max_absolute_difference": max_difference,
        "reference_success_rate": reference, "seed": 13,
        "users": 500, "logs_per_condition": 100, "shows_per_log": 10_000,
        "alphas": [0, 0.5, 0.9], "ratings_sha256": RATINGS_SHA256,
        "python": platform.python_version(), "numpy": np.__version__,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    (args.output / "verification.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Verified all {len(rows)} historical metrics; max difference: {max_difference:g}")
    print(f"Reference success rate: {reference:.8f}")


if __name__ == "__main__":
    main()
