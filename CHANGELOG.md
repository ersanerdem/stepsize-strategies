# Changelog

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
