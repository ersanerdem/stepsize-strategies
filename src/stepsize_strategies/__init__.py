"""A priori variable step size strategies for the Euler method and Taylor methods.

Strategies from the work of the research group at Necmettin Erbakan University
(Çelik Kızılkan; Çelik Kızılkan and Aydın) for

* one equation ``x' = f(t, x)``: :func:`picard`, :func:`error_analysis`, :func:`picard_error`
* one equation, Taylor methods of order 1-8: :func:`taylor`
* linear systems ``X' = A X``: :func:`linear_system`
* non-linear systems ``X' = A X + phi(t, X)``: :func:`nonlinear_system`
* the same methods with a fixed step, to compare against: :mod:`stepsize_strategies.baselines`

Example
-------
>>> import stepsize_strategies as sss
>>> sol = sss.error_analysis("t + x", x0=1, a=1, b=1, delta=1e-3)
>>> sol.reached_end
True
"""

from . import baselines
from ._core import ComputationError
from ._expr import ExpressionError
from .api import (
    error_analysis,
    linear_system,
    nonlinear_system,
    picard,
    picard_error,
    taylor,
)
from .result import Solution

__version__ = "0.2.1"

__all__ = [
    "baselines",
    "ComputationError",
    "ExpressionError",
    "Solution",
    "error_analysis",
    "linear_system",
    "nonlinear_system",
    "picard",
    "picard_error",
    "taylor",
    "__version__",
]
