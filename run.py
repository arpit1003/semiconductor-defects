"""Train on earlier production, test on later production, and measure the effect of leakage."""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from model import auc, average_precision, caught, cross_validate, fit_predict, load

HERE = Path(__file__).parent
GRID = list(product([10, 20, 40, 80, 1000], [0.01, 0.1, 1.0]))   # sensors kept, penalty
TEAL, RED, GREY = "#1f7a78", "#c0392b", "#aab4b8"


def forward_score(args):
    """Mean AUC when training on the past and validating on the next block, training part only."""
    k, lam = args
    X, y, _ = load()
    n = int(0.7 * len(y))
    cuts = np.linspace(0.4 * n, n, 4).astype(int)
    return float(np.mean([auc(y[a:b], fit_predict(X[:a], y[:a], X[a:b], k, lam))
                          for a, b in zip(cuts, cuts[1:])]))


def leakage_job(args):
    """Cross-validated AUC for one random split, with or without leakage and shuffled labels."""
    seed, leak, shuffle, k, lam = args
    X, y, _ = load()
    rng = np.random.default_rng(seed)
    if shuffle:
        y = rng.permutation(y)      # labels carry no information, so the true AUC is 0.5
    return cross_validate(X, y, k, lam, rng, leak)


def main():
    X, y, time = load()
    n = int(0.7 * len(y))
    with ProcessPoolExecutor(5) as pool:
        grid = list(pool.map(forward_score, GRID))
        k, lam = GRID[int(np.argmax(grid))]
        jobs = [(s, leak, sh, k, lam)
                for sh in (False, True) for leak in (False, True) for s in range(20)]
        cv = np.array(list(pool.map(leakage_job, jobs, chunksize=4))).reshape(4, 20)
    s, t = fit_predict(X[:n], y[:n], X[n:], k, lam), y[n:]

    rng = np.random.default_rng(0)
    good, bad = np.flatnonzero(t == 0), np.flatnonzero(t == 1)
    boot = []
    for _ in range(3000):
        i = np.concatenate([rng.choice(good, len(good)), rng.choice(bad, len(bad))])
        boot.append((auc(t[i], s[i]), average_precision(t[i], s[i]), caught(t[i], s[i], 0.2)))
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    values = (auc(t, s), average_precision(t, s), caught(t, s, 0.2))
    out = {"chosen": {"sensors": k, "penalty": lam, "validation_auc": max(grid)},
           "train": {"items": n, "failures": int(y[:n].sum()), "until": str(time[n - 1])},
           "test": {"items": len(t), "failures": int(t.sum()), "failure_rate": float(t.mean())}}
    for name, v, a, b in zip(("auc", "average_precision", "caught_inspecting_20_percent"),
                             values, lo, hi):
        out["test"][name] = {"value": round(v, 3), "interval_95": [round(a, 3), round(b, 3)]}
    names = ["real_correct", "real_leaky", "shuffled_correct", "shuffled_leaky"]
    out["cross_validation_auc"] = {m: {"mean": round(float(v.mean()), 3),
                                       "sd": round(float(v.std(ddof=1)), 3)}
                                   for m, v in zip(names, cv)}
    print(json.dumps(out, indent=2))
    (HERE / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    share = np.linspace(0, 1, 101)
    a.plot(share * 100, [100 * caught(t, s, q) for q in share], color=TEAL, lw=2, label="Model")
    a.plot([0, 100], [0, 100], "--", color=GREY, label="Random inspection")
    a.set(title="Failures found in later production", xlabel="Items inspected (%)",
          ylabel="Failures found (%)")
    a.legend(frameon=False)
    for i, (v, colour) in enumerate(zip(cv, (TEAL, RED, TEAL, RED))):
        b.plot(i + np.linspace(-0.15, 0.15, 20), v, "o", ms=4, color=colour, alpha=0.7)
        b.text(i, v.max() + 0.015, f"{v.mean():.2f}", ha="center")
    b.axhline(0.5, ls="--", color=GREY)
    b.set(title="What leakage does to the score", ylabel="Cross-validated AUC", xticks=range(4),
          ylim=(0.35, 1),
          xticklabels=["Correct", "Leaky", "Correct,\nshuffled", "Leaky,\nshuffled"])
    week = time.dt.to_period("W").dt.start_time
    rate = 100 * np.array([y[(week == w).to_numpy()].mean() for w in week.unique()])
    c.bar(range(len(rate)), rate, color=TEAL)
    c.set(title="Failure rate by week", ylabel="Failed items (%)",
          xticks=range(0, len(rate), 3),
          xticklabels=[w.strftime("%d %b") for w in week.unique()[::3]])
    for ax in (a, b, c):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "results.png", dpi=150)


if __name__ == "__main__":
    main()
