"""Reproduce the double descent phenomenon with polynomial regression.

Recipe:
1. Create a small dummy dataset of size n.
2. Fit a polynomial regression of degree m, for m = 1 .. M with M > n,
   using the minimum-norm least-squares solution.
3. Plot train and test loss against m.

Below the interpolation threshold (m + 1 < n) the classic U-shaped
bias-variance curve appears: test loss falls, then explodes as the fit starts
chasing noise. At the threshold (m + 1 = n) the model can interpolate every
training point and test loss peaks. Beyond it, among the infinitely many
interpolating solutions, `lstsq`/`pinv` return the MINIMUM-NORM one — an
implicit regularizer that gets stronger as capacity grows, so test loss comes
back DOWN: the second descent.

Legendre features on [-1, 1] are used instead of raw powers so high degrees
stay numerically well-conditioned.
"""
from __future__ import annotations

import argparse

import numpy as np


def make_data(n_train: int, n_test: int, noise: float, rng: np.random.Generator):
    def f(x):
        return np.sin(2.5 * np.pi * x)

    x_train = rng.uniform(-1, 1, n_train)
    x_test = np.linspace(-1, 1, n_test)
    y_train = f(x_train) + rng.normal(0, noise, n_train)
    y_test = f(x_test) + rng.normal(0, noise, n_test)
    return x_train, y_train, x_test, y_test


def fit_min_norm(x: np.ndarray, y: np.ndarray, degree: int) -> np.ndarray:
    """Min-norm least squares over Legendre features of the given degree."""
    phi = np.polynomial.legendre.legvander(x, degree)
    coef, *_ = np.linalg.lstsq(phi, y, rcond=None)
    return coef


def mse(x: np.ndarray, y: np.ndarray, coef: np.ndarray) -> float:
    phi = np.polynomial.legendre.legvander(x, len(coef) - 1)
    return float(np.mean((phi @ coef - y) ** 2))


def run(n_train: int, max_degree: int, noise: float, seed: int, n_trials: int):
    degrees = np.arange(1, max_degree + 1)
    train_curve, test_curve = [], []
    for m in degrees:
        tr, te = [], []
        for t in range(n_trials):  # average trials to smooth the curve
            rng = np.random.default_rng(seed + t)
            x_train, y_train, x_test, y_test = make_data(n_train, 500, noise, rng)
            coef = fit_min_norm(x_train, y_train, m)
            tr.append(mse(x_train, y_train, coef))
            te.append(mse(x_test, y_test, coef))
        train_curve.append(np.mean(tr))
        test_curve.append(np.mean(te))
    return degrees, np.array(train_curve), np.array(test_curve)


def main() -> None:
    ap = argparse.ArgumentParser(description="Double descent with polynomial regression")
    ap.add_argument("--n-train", type=int, default=25, help="training set size n")
    ap.add_argument("--max-degree", type=int, default=300, help="largest degree m (>> n)")
    ap.add_argument("--noise", type=float, default=0.25)
    ap.add_argument("--trials", type=int, default=20, help="random datasets to average over")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="double_descent.png")
    args = ap.parse_args()

    degrees, train_c, test_c = run(args.n_train, args.max_degree, args.noise, args.seed, args.trials)

    interp = args.n_train - 1  # smallest degree whose feature count reaches n
    print(f"{'degree':>6} {'train MSE':>12} {'test MSE':>12}")
    for m, tr, te in zip(degrees, train_c, test_c):
        if m <= interp + 5 or m % 10 == 0:
            marker = "  <- interpolation threshold" if m == interp else ""
            print(f"{m:>6} {tr:>12.4f} {te:>12.4g}{marker}")

    peak_m = degrees[np.argmax(test_c)]
    classic = test_c[degrees < interp]
    over = test_c[degrees > interp]
    classic_best = degrees[np.argmin(classic)]
    over_best = degrees[interp + np.argmin(over)]
    print(f"\nclassic regime:          best test MSE {classic.min():.4f} at m={classic_best}")
    print(f"interpolation threshold: test loss peaks near m={peak_m}")
    print(f"overparameterized:       second descent reaches {over.min():.4f} at m={over_best}"
          f"{' - BELOW the classic minimum' if over.min() < classic.min() else ''}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(degrees, train_c, label="train MSE", lw=2)
    ax.plot(degrees, test_c, label="test MSE", lw=2)
    ax.axvline(interp, color="gray", ls="--", label=f"interpolation threshold (m={interp})")
    ax.set_yscale("log")
    ax.set_xlabel("polynomial degree m")
    ax.set_ylabel("MSE (log scale)")
    ax.set_title(f"Double descent: min-norm polynomial regression (n={args.n_train})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"plot saved to {args.out}")


if __name__ == "__main__":
    main()
