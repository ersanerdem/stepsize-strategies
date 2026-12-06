r"""Fixed-step baselines: the same methods, with one constant step size.

A step size strategy is worth its cost only if it beats the plain method with a constant
step. These functions give that plain method, with the same inputs and the same
:class:`~stepsize_strategies.Solution` object as the strategies, so that every strategy
can be compared with *the same method at a fixed step*:

=========================================================  ===============================
Strategy                                                   Fixed-step counterpart
=========================================================  ===============================
``picard``, ``error_analysis``, ``picard_error``           :func:`euler`
``linear_system``, ``nonlinear_system``                    :func:`euler` (``A=``, ``phi=``)
``taylor`` of order ``k``                                  :func:`taylor` with ``order=k``
=========================================================  ===============================

With a constant step either many steps are wasted where a larger one would do, or the local
error exceeds ``delta`` in some steps; the strategy avoids both. :func:`guaranteed_fixed_step`
gives the constant step that keeps the guarantee of a strategy run, the fair
(and expensive) fixed-step competitor.

Example
-------
>>> import stepsize_strategies as sss
>>> sol = sss.error_analysis("t + x", x0=1, a=1, b=1, delta=1e-3)
>>> h = sss.baselines.guaranteed_fixed_step(sol)
>>> fixed = sss.baselines.euler("t + x", x0=1, a=1, h=h)
>>> fixed.reached_end
True
"""

from __future__ import annotations

import math
from numbers import Integral

import numpy as np
import sympy as sp
from scipy.linalg import expm

from . import _core
from ._core import ComputationError
from .api import (
    DEFAULT_MAX_STEPS,
    MAX_TAYLOR_ORDER,
    Expression,
    Number,
    _check_steps,
    _expression,
    _matrix,
    _names,
    _number,
    _taylor_derivatives,
    _vector,
)
from .result import Solution

_END_TOLERANCE = _core._END_TOLERANCE


def _step_sizes(a: float, h: float, max_steps: int) -> list[float]:
    """Steps of size ``h`` covering ``[0, a]``; the last one is shortened to end exactly at ``a``."""
    if not a > 0:
        raise ComputationError("a must be greater than 0.")
    if not h > 0:
        raise ComputationError("h must be greater than 0.")
    if a / h > max_steps * (1 + 1e-9):
        raise _core._too_many(max_steps)
    # The number of steps is decided from a / h, not by adding h up: with h = a / N the sum of N steps can miss a by
    # more than a fixed tolerance (many steps), which used to give N + 1 steps, the last one tiny.
    ratio = a / h
    count = round(ratio) if abs(ratio - round(ratio)) <= 1e-9 * max(1.0, ratio) else math.ceil(ratio)
    count = max(count, 1)
    if count > max_steps:
        raise _core._too_many(max_steps)
    return [h] * (count - 1) + [a - h * (count - 1) if count > 1 else a]


def euler(f: Expression | None = None, *, x0, a: Number, h: Number, t0: Number = 0.0,
          A=None, phi=None, max_steps: int = DEFAULT_MAX_STEPS) -> Solution:
    r"""Euler's method with the constant step ``h``.

    The fixed-step counterpart of ``picard``, ``error_analysis``, ``picard_error``,
    ``linear_system`` and ``nonlinear_system``. Give either

    * ``f``: one equation ``x' = f(t, x)`` (``x0`` a number), or
    * ``A`` (and optionally ``phi``): the system ``X' = A X + phi(t, X)`` with the same
      input format as :func:`~stepsize_strategies.linear_system` and
      :func:`~stepsize_strategies.nonlinear_system` (``x0`` a list). Without ``phi`` it is
      the linear system ``X' = A X``.

    The steps are ``h, h, ..., h, r``: the last one is shortened to
    :math:`r = a - n h` so that the integration ends exactly at ``t0 + a``.

    Parameters
    ----------
    h:
        The constant step.
    a, t0, x0, max_steps:
        As in the strategies: the interval is ``[t0, t0 + a]``. (Unlike the strategies there
        is no ``b``: no rectangle is needed because no bound is computed.)
    """
    if (f is None) == (A is None):
        raise ValueError("give either f (one equation) or A (a system), not both and not neither")
    if f is not None and phi is not None:
        raise ValueError("phi goes with A; for one equation put everything into f")
    max_steps = _check_steps(max_steps)
    t_start, length, step_h = _number(t0, "t0"), _number(a, "a"), _number(h, "h")
    steps = _step_sizes(length, step_h, max_steps)

    if f is not None:
        expr = _expression(f, _names(1, system=False), "f")
        f_fn = sp.lambdify((_core.TIME_SYMBOL, _core.STATE_SYMBOLS[0]), expr, modules="numpy")
        start = _number(x0, "x0")
        t, x = [t_start], [start]
        for step in steps:
            slope = _core._scalar_value(f_fn, t[-1], x[-1])
            x.append(x[-1] + step * slope)
            t.append(t[-1] + step)
            _core._check_finite([x[-1], t[-1]])
        params = {"f": str(expr), "x0": start}
        values = np.asarray(x, dtype=float)
        local_error = None
    else:
        matrix = _matrix(A)
        n = len(matrix)
        if n > len(_core.STATE_SYMBOL_NAMES) and phi is not None:
            raise ValueError(f"systems with phi support up to {len(_core.STATE_SYMBOL_NAMES)} equations")
        start = _vector(x0, n)
        mat = np.asarray(matrix)
        model = None
        phi_text = None
        if phi is not None:
            if isinstance(phi, (str, sp.Basic)):
                raise ValueError(f"phi must be a list of {n} formulas, one per equation")
            phi = list(phi)
            if len(phi) != n:
                raise ValueError(f"phi must be a list of {n} formulas, one per equation, got {len(phi)}")
            exprs = [_expression(p, _names(n, system=True), f"phi[{j}]") for j, p in enumerate(phi)]
            model = _core.build_nonlinear_model(matrix, exprs)
            phi_text = [str(e) for e in exprs]
        y = np.asarray(start, dtype=float).reshape(-1, 1)
        t, columns = [t_start], [y[:, 0].copy()]
        errors = []
        for step in steps:
            rhs = mat @ y
            if model is not None:
                forcing = model.phi(t[-1], *y[:, 0])
                if forcing.shape != (n,) or not np.all(np.isfinite(forcing)):
                    raise ComputationError("phi is not finite at a computed point.")
                rhs = rhs + forcing.reshape(-1, 1)
            y_next = y + step * rhs
            _core._check_finite(y_next)
            if model is None:  # linear: the local error is known exactly, as in linear_system
                errors.append(float(np.linalg.norm(expm(mat * step) @ y - y_next)))
            y = y_next
            t.append(t[-1] + step)
            columns.append(y[:, 0].copy())
        params = {"A": matrix, "x0": start}
        if phi_text is not None:
            params["phi"] = phi_text
        values = np.asarray(columns, dtype=float)
        local_error = np.asarray(errors, dtype=float) if model is None else None

    return Solution(
        method="fixed_euler",
        t=np.asarray(t, dtype=float),
        x=values,
        h=np.asarray(steps, dtype=float),
        local_error=local_error,
        parameters={**params, "t0": t_start, "a": length, "h": step_h, "fixed_step": True},
    )


def taylor(f: Expression, *, order: int, x0: Number, a: Number, h: Number, t0: Number = 0.0,
           max_steps: int = DEFAULT_MAX_STEPS) -> Solution:
    r"""Taylor method of order ``order`` with the constant step ``h``.

    The fixed-step counterpart of :func:`~stepsize_strategies.taylor`: one step is

    .. math:: x_{i+1} = x_i + \sum_{m=1}^{k} \frac{h^m}{m!}\, x^{(m)}(t_i),

    with the derivatives along the solution computed exactly with SymPy, by the same code
    as the strategy. The last step is shortened to end exactly at ``t0 + a``.
    ``order=1`` is :func:`euler`.
    """
    if isinstance(order, bool) or not isinstance(order, Integral) or not 1 <= order <= MAX_TAYLOR_ORDER:
        raise ValueError(f"order must be an integer between 1 and {MAX_TAYLOR_ORDER}")
    k = int(order)
    max_steps = _check_steps(max_steps)
    t_start, length, step_h = _number(t0, "t0"), _number(a, "a"), _number(h, "h")
    steps = _step_sizes(length, step_h, max_steps)
    expr = _expression(f, _names(1, system=False), "f")
    derivs = _taylor_derivatives(expr, k - 1)  # D_0 .. D_{k-1} are enough for one step
    start = _number(x0, "x0")

    t, x = [t_start], [start]
    for step in steps:
        increment = 0.0
        power = 1.0
        for m in range(1, k + 1):
            power *= step
            increment += power / math.factorial(m) * _core._scalar_value(derivs[m - 1], t[-1], x[-1])
        x.append(x[-1] + increment)
        t.append(t[-1] + step)
        _core._check_finite([x[-1], t[-1]])

    return Solution(
        method="fixed_taylor",
        t=np.asarray(t, dtype=float),
        x=np.asarray(x, dtype=float),
        h=np.asarray(steps, dtype=float),
        parameters={"f": str(expr), "order": k, "t0": t_start, "x0": start, "a": length,
                    "h": step_h, "fixed_step": True},
    )


def guaranteed_fixed_step(result: Solution) -> float:
    r"""The constant step that gives the same guarantee as a strategy run.

    Returns :math:`h = \min_i h_i` over the steps of ``result``. Every step of the strategy
    is at least this long, so a fixed step of this size is never longer than a step the
    strategy itself allowed. The last step is left out when the run reached the end of the
    interval, because it is shortened only to end exactly at ``t0 + a`` and says nothing
    about what the strategy allowed there. (A run that has a single step took the whole
    interval; its step is returned.)

    Raises ``ValueError`` for a run without steps and for the result of a fixed-step method.
    """
    if result.method.startswith("fixed_"):
        raise ValueError("result is already a fixed-step run; pass the result of a strategy")
    steps = np.asarray(result.h, dtype=float)
    if steps.size == 0:
        raise ValueError("the strategy took no step, so there is no step size to take over")
    if result.reached_end and steps.size > 1:
        steps = steps[:-1]
    return float(steps.min())


__all__ = ["euler", "taylor", "guaranteed_fixed_step"]
