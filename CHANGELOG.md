# Changelog

## 0.2.2 (unreleased)

- Fixed-step baselines: with `h = a / N` and many steps, round-off could give `N + 1` steps, the last one
  tiny. The number of steps is now taken from `a / h` (tolerance 1e-9 relative), so `a=10, h=0.1` is
  exactly 100 steps and `h = a / 10**6` exactly a million.
- `Solution.plot()`: the step-size panel now draws the last step as a segment up to `t_final`
  (it was a single point).

## 0.2.1 (unreleased)

- New `stepsize_strategies.baselines`: the same methods with a constant step, to show what a
  strategy gains. `baselines.euler(...)` (one equation `f=`, or a system `A=` / `phi=` with the
  input format of `linear_system` / `nonlinear_system`) and `baselines.taylor(..., order=k)`.
  The last step is shortened to end at `t0 + a`; the result is a normal `Solution`
  (`t`, `x`, `h`, `summary()`, `plot()`).
- `baselines.guaranteed_fixed_step(result)`: the constant step `min h_i` (last step left out)
  that keeps the guarantee of a strategy run. Tests check on the logistic, pendulum, SIR and
  Lotka-Volterra examples that the true local error of the fixed-step method never exceeds `delta`.
- `taylor` and the Taylor baseline share one derivative routine.

## 0.2.0 (unreleased)

- New `taylor(f, order=k, ...)`: Taylor methods of order 1-8 for `x' = f(t, x)` with the
  a priori step `h = min{a, b/M_1, ((k+1)! delta / M_{k+1})^(1/(k+1))}`, the higher-order
  generalisation of `error_analysis` (`order=1` gives the same steps). The derivatives
  along the solution are computed exactly with SymPy. The local error of every step is
  guaranteed to stay below `delta`; the bound of every step is in `Solution.error_bound`.
- `Solution.error_bound`, also in `summary()` and `to_dataframe()`.
- `CITATION.cff`: ORCID of the author; `.zenodo.json` for Zenodo archiving.

## 0.1.0 (2026-11-24)

First release. The numerical core of the
[Step Size Strategies web application](https://stepsizestrategies.pythonanywhere.com)
as a Python package:

- `picard`, `error_analysis`, `picard_error` for one equation `x' = f(t, x)`
- `linear_system` for `X' = A X` (local error with the matrix exponential)
- `nonlinear_system` for `X' = A X + phi(t, X)`, up to 4 equations
- exact symbolic derivatives with SymPy, safe parsing of formulas given as text
- `Solution` object with `summary()`, `to_dataframe()` and `plot()`
- `legacy=True` reproduces the numbers of the original 2018 web application
