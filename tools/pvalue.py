"""Record statistics in the modded-nanogpt style, from the RESULT line at the end of each run log.

Is the mean validation loss below the target? (one-sided one-sample t-test; records need p < 0.01)
    python tools/pvalue.py records/<record>/logs/*.txt --target 3.10

Is the new mean training time lower than the old? (one-sided Welch t-test)
    python tools/pvalue.py records/<new>/logs/*.txt --baseline records/<old>/logs/*.txt

No SciPy needed: the Student t distribution comes from the regularized incomplete beta function.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def read_results(paths: list[str]) -> list[dict]:
    results = []
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.startswith("RESULT "):
                results.append(json.loads(line[len("RESULT "):]))
    return results


def _betacf(a: float, b: float, x: float) -> float:
    # Continued fraction for the incomplete beta function (Numerical Recipes, betacf)
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c
        c = c if abs(c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c
        c = c if abs(c) > 1e-300 else 1e-300
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(log_front) * _betacf(a, b, x) / a
    return 1.0 - math.exp(log_front) * _betacf(b, a, 1.0 - x) / b


def t_sf(t: float, df: float) -> float:
    """P(T > t) for Student's t with df degrees of freedom."""
    tail = 0.5 * betainc(df / 2.0, 0.5, df / (df + t * t))
    return tail if t >= 0 else 1.0 - tail


def mean_sd(xs: list[float]) -> tuple[float, float]:
    m = sum(xs) / len(xs)
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def below_target(losses: list[float], target: float) -> tuple[float, float, float]:
    """One-sided test of H1: mean loss < target. Returns (mean, sd, p)."""
    m, sd = mean_sd(losses)
    t = (target - m) / (sd / math.sqrt(len(losses)))
    return m, sd, t_sf(t, len(losses) - 1)


def faster_than(new: list[float], old: list[float]) -> tuple[float, float, float]:
    """One-sided Welch test of H1: mean(new) < mean(old). Returns (mean_new, mean_old, p)."""
    m1, s1 = mean_sd(new)
    m2, s2 = mean_sd(old)
    v1, v2 = s1 * s1 / len(new), s2 * s2 / len(old)
    t = (m2 - m1) / math.sqrt(v1 + v2)
    df = (v1 + v2) ** 2 / (v1 * v1 / (len(new) - 1) + v2 * v2 / (len(old) - 1))
    return m1, m2, t_sf(t, df)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+")
    parser.add_argument("--target", type=float)
    parser.add_argument("--baseline", nargs="+")
    args = parser.parse_args()
    results = [r for r in read_results(args.logs) if r.get("complete")]
    if len(results) < 2:
        raise SystemExit(f"need at least 2 complete runs, found {len(results)}")
    losses = [r["val_loss"] for r in results]
    times = [r["train_time_s"] for r in results]
    print(f"runs: {len(results)}  seeds: {sorted(r['seed'] for r in results)}")
    print(f"val_loss mean {sum(losses) / len(losses):.4f}  train_time mean {sum(times) / len(times):.1f}s")
    if args.target is not None:
        m, sd, p = below_target(losses, args.target)
        print(f"mean val_loss {m:.4f} (sd {sd:.4f}) below target {args.target}: p = {p:.4g}")
    if args.baseline:
        old = [r["train_time_s"] for r in read_results(args.baseline) if r.get("complete")]
        m1, m2, p = faster_than(times, old)
        print(f"mean train_time {m1:.1f}s vs baseline {m2:.1f}s: p = {p:.4g}")


if __name__ == "__main__":
    main()
