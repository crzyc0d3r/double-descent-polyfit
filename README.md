# Double descent in polynomial regression

A minimal, self-contained demonstration of the **double descent phenomenon**
using nothing but polynomial regression.

Conventional wisdom (the bias-variance trade-off) says test error follows a
U-shape as model capacity grows: underfit, sweet spot, overfit. But if you
keep increasing capacity *past the interpolation threshold* — the point where
the model has enough parameters to fit every training point exactly — test
error often comes back **down** again. That second drop is double descent,
and it is routinely observed in deep networks. It challenges the classic
trade-off, and why it happens is still an open question; one leading theory
is that the training procedure applies an *implicit regularization* that
picks a well-behaved solution among all the interpolating ones.

This repo shows the whole effect in seconds, no neural network required:

1. Create a small dummy dataset of size $`n`$ (noisy sine).
2. Fit polynomial regressions of degree $`m=1,\dots,M`$ with $`n`$ smaller than $`M`$, using the
   **minimum-norm** least-squares solution (what `numpy.linalg.lstsq` returns
   for underdetermined systems — this is the implicit regularizer that makes
   the second descent appear).
3. Plot train and test MSE against `m`, averaged over several random datasets.

The output plot shows: training loss marching to zero, test loss falling then
spiking as `m` approaches the interpolation threshold ($`m=n-1`$), and then
descending again in the overparameterized regime. With the defaults (`n=25`,
degrees up to 300) the second descent doesn't just recover — it drops *below*
the best classic-regime test loss (~0.32 at `m=300` vs. ~0.46 at `m=5`,
against a noise floor of 0.0625): more capacity beyond interpolation
generalizes better here.

![Double descent in polynomial regression workflow from Noisy sine samples to Compare the curves around the interpolation threshold](docs/architecture.svg)

## Code map

| File | Responsibility |
| --- | --- |
| [`double_descent.py`](double_descent.py) | Everything: data generation (`make_data`), min-norm fitting over Legendre features (`fit_min_norm`), the degree sweep with trial averaging (`run`), and the CLI/plotting (`main`). |
| [`requirements.txt`](requirements.txt) | numpy + matplotlib. |

Legendre features (`numpy.polynomial.legendre.legvander`) are used instead of
raw powers $`x^k`$ for numerical conditioning at high degree. The choice of
basis also affects which interpolating polynomial has minimum coefficient norm.

## Run it

```bash
pip install -r requirements.txt
python double_descent.py                    # defaults: n=25, degrees 1..300
python double_descent.py --n-train 30 --max-degree 200 --trials 30
```

Prints a per-degree loss table and writes `double_descent.png`.

Things to try: shrink `--trials` to 1 to see how noisy a single run is, raise
`--noise`, or move `--n-train` and watch the test-loss peak follow the
interpolation threshold.
