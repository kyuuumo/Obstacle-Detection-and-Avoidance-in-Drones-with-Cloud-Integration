"""Paired synthetic replay of a single visible target at 20 Hz. Standard library only."""
import argparse
import csv
import math
import random
import statistics as stats
from pathlib import Path

HZ = 20
FRAMES = range(20)


def masks(phase):
    # Five phases give each frame exactly one omission per pattern.
    return {"isolated": set(range(phase, 20, 5)),
            "burst": set(range(phase * 4, phase * 4 + 4))}


def encounter(rng, turn):
    # One lateral coordinate in metres. Two warm-up measurements precede scoring.
    speed = rng.uniform(.5, 2.5)
    change = rng.randint(4, 15) if turn else 100
    truth = {t: speed * (t - 10 - 2 * max(t - change, 0)) / HZ
             for t in range(-2, 20)}
    obs = {t: value + rng.gauss(0, .02) for t, value in truth.items()}
    return truth, obs


def error(truth, obs, missing, method):
    """RMSE on the four withheld positions. No future measurements are used."""
    a, b = -2, -1
    squares = []
    for t in FRAMES:
        if t not in missing:
            a, b = b, t
            continue
        estimate = obs[b]
        if method == "velocity":
            estimate += (obs[b] - obs[a]) * (t - b) / (b - a)
        elif method != "hold":
            raise ValueError(method)
        squares.append((estimate - truth[t]) ** 2)
    return math.sqrt(stats.mean(squares))


def results(seed=2026, n=250):
    rng = random.Random(seed)
    for motion in ("straight", "reversal"):
        for i in range(n):
            truth, obs = encounter(rng, motion == "reversal")
            for method in ("hold", "velocity"):
                scores = {"isolated": [], "burst": []}
                for phase in range(5):
                    for key, missing in masks(phase).items():
                        scores[key].append(error(truth, obs, missing, method))
                a, b = (stats.mean(scores[k]) for k in ("isolated", "burst"))
                yield dict(motion=motion, encounter=i, method=method,
                           isolated_m=a, burst_m=b, paired_delta_m=b - a)


def summarise(rows, seed):
    rng = random.Random(seed)
    for motion, method in sorted({(x["motion"], x["method"]) for x in rows}):
        sample = [x for x in rows if (x["motion"], x["method"]) == (motion, method)]
        delta = [x["paired_delta_m"] for x in sample]
        n = len(delta)
        # One independent unit is an entire trajectory with all five phases.
        boot = sorted(stats.fmean(rng.choices(delta, k=n)) for _ in range(2000))
        yield dict(motion=motion, method=method, encounters=n,
                   isolated_m=round(stats.fmean(x["isolated_m"] for x in sample), 6),
                   burst_m=round(stats.fmean(x["burst_m"] for x in sample), 6),
                   paired_delta_m=round(stats.fmean(delta), 6),
                   lower95_m=round(boot[49], 6), upper95_m=round(boot[1949], 6))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--encounters", type=int, default=250, help="Per motion type")
    parser.add_argument("--output", type=Path, default=Path("outputs/gaps"))
    args = parser.parse_args()
    if args.encounters < 2:
        parser.error("Use at least two encounters per motion type")
    args.output.mkdir(parents=True, exist_ok=False)
    rows = list(results(args.seed, args.encounters))
    summary = list(summarise(rows, args.seed + 1))
    for file, data in [("trials.csv", rows), ("summary.csv", summary)]:
        with (args.output / file).open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    print((args.output / "summary.csv").read_text())


if __name__ == "__main__":
    main()
