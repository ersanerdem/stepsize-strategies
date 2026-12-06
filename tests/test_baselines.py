import math
import unittest

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.linalg import expm

import stepsize_strategies as sss
from stepsize_strategies import baselines
from stepsize_strategies import _core

try:
    import matplotlib
    matplotlib.use("Agg")
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


class FixedEulerTests(unittest.TestCase):
    def test_hand_computed_steps(self):
        # x' = x, x(0) = 1, h = 0.5: 1 -> 1.5 -> 2.25
        sol = baselines.euler("x", x0=1, a=1, h=0.5)
        np.testing.assert_allclose(sol.t, [0, 0.5, 1.0])
        np.testing.assert_allclose(sol.x, [1, 1.5, 2.25])
        np.testing.assert_allclose(sol.h, [0.5, 0.5])
        self.assertEqual(sol.method, "fixed_euler")
        self.assertTrue(sol.reached_end)

    def test_hand_computed_steps_with_t(self):
        # x' = t + x, h = 0.5: x1 = 1 + 0.5 * 1 = 1.5, x2 = 1.5 + 0.5 * (0.5 + 1.5) = 2.5
        sol = baselines.euler("t + x", x0=1, a=1, h=0.5)
        np.testing.assert_allclose(sol.x, [1, 1.5, 2.5])

    def test_last_step_is_shortened(self):
        sol = baselines.euler("x", x0=1, a=1, h=0.4)
        np.testing.assert_allclose(sol.h, [0.4, 0.4, 0.2])
        self.assertAlmostEqual(sol.t[-1], 1.0)
        # x2 = 1.4 * 1.4 = 1.96, last step 0.2: 1.96 * 1.2
        self.assertAlmostEqual(sol.x[-1], 1.96 * 1.2)

    def test_h_larger_than_interval_is_one_step(self):
        sol = baselines.euler("x", x0=1, a=1, h=5)
        np.testing.assert_allclose(sol.h, [1.0])
        np.testing.assert_allclose(sol.x, [1, 2])

    def test_t0_and_text_inputs(self):
        sol = baselines.euler("x", x0="1", a="1", h="0,5", t0=2)
        np.testing.assert_allclose(sol.t, [2, 2.5, 3])

    def test_linear_system_matches_hand_computation(self):
        # X' = A X with A = [[0, 1], [-1, 0]], X0 = (1, 0), h = 0.5: X1 = (1, -0.5)
        sol = baselines.euler(A=[[0, 1], [-1, 0]], x0=[1, 0], a=1, h=0.5)
        self.assertEqual(sol.x.shape, (3, 2))
        np.testing.assert_allclose(sol.x[1], [1, -0.5])
        np.testing.assert_allclose(sol.x[2], [1 - 0.25, -0.5 - 0.5])
        # the local error is known for linear systems, as in linear_system
        y0 = np.array([1.0, 0.0])
        expected = np.linalg.norm(expm(0.5 * np.array([[0, 1], [-1, 0]])) @ y0 - sol.x[1])
        self.assertAlmostEqual(sol.local_error[0], expected)

    def test_nonlinear_system_matches_hand_computation(self):
        # x' = x - 0.5 x y, y' = -0.5 y + 0.25 x y at (2, 1), h = 0.1
        sol = baselines.euler(A=[[1, 0], [0, -0.5]], phi=["-0.5*x*y", "0.25*x*y"], x0=[2, 1], a=0.2, h=0.1)
        first = np.array([2 + 0.1 * (2 - 1.0), 1 + 0.1 * (-0.5 + 0.5)])
        np.testing.assert_allclose(sol.x[1], first)
        x, y = first
        np.testing.assert_allclose(sol.x[2], [x + 0.1 * (x - 0.5 * x * y), y + 0.1 * (-0.5 * y + 0.25 * x * y)])
        self.assertIsNone(sol.local_error)

    def test_same_interface_as_strategies(self):
        sol = baselines.euler("t + x", x0=1, a=1, h=0.25)
        self.assertEqual(sol.t.shape, (5,))
        self.assertEqual(sol.x.shape, (5,))
        self.assertEqual(sol.h.shape, (4,))
        info = sol.summary()
        self.assertEqual(info["steps"], 4)
        self.assertEqual(info["smallest_step"], 0.25)
        self.assertTrue(info["reached_end"])
        self.assertIn("fixed_euler", repr(sol))

    @unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is not installed")
    def test_plot(self):
        self.assertEqual(len(baselines.euler(A=[[0, 1], [-1, 0]], x0=[1, 0], a=1, h=0.1).plot().get_lines()), 2)

    def test_input_checks(self):
        with self.assertRaises(ValueError):
            baselines.euler(x0=1, a=1, h=0.1)  # neither f nor A
        with self.assertRaises(ValueError):
            baselines.euler("x", A=[[1]], x0=1, a=1, h=0.1)  # both
        with self.assertRaises(ValueError):
            baselines.euler("x", phi=["x"], x0=1, a=1, h=0.1)
        with self.assertRaises(ValueError):
            baselines.euler(A=[[1, 0], [0, 1]], x0=[1, 0, 0], a=1, h=0.1)
        with self.assertRaises(ValueError):
            baselines.euler(A=[[1, 0], [0, 1]], phi=["x*y"], x0=[1, 0], a=1, h=0.1)
        with self.assertRaises(sss.ComputationError):
            baselines.euler("x", x0=1, a=1, h=0)
        with self.assertRaises(sss.ComputationError):
            baselines.euler("x", x0=1, a=1, h=1e-9, max_steps=1000)
        with self.assertRaises(sss.ExpressionError):
            baselines.euler("x + y", x0=1, a=1, h=0.1)


class FixedTaylorTests(unittest.TestCase):
    def test_hand_computed_steps(self):
        # x' = x, order 2, h = 0.5: x -> x (1 + h + h^2/2) = 1.625 x
        sol = baselines.taylor("x", order=2, x0=1, a=1, h=0.5)
        np.testing.assert_allclose(sol.x, [1, 1.625, 1.625**2])
        self.assertEqual(sol.method, "fixed_taylor")

    def test_hand_computed_steps_with_t(self):
        # x' = t + x, x'' = 1 + t + x. (0, 1): 1 + 0.5 * 1 + 0.125 * 2 = 1.75
        # (0.5, 1.75): 1.75 + 0.5 * 2.25 + 0.125 * 3.25 = 3.28125
        sol = baselines.taylor("t + x", order=2, x0=1, a=1, h=0.5)
        np.testing.assert_allclose(sol.x, [1, 1.75, 3.28125])

    def test_order_one_is_euler(self):
        a = baselines.taylor("t + x", order=1, x0=1, a=1, h=0.3)
        b = baselines.euler("t + x", x0=1, a=1, h=0.3)
        np.testing.assert_allclose(a.x, b.x)
        np.testing.assert_allclose(a.h, b.h)

    def test_same_step_as_the_strategy_formula(self):
        # one Taylor step of the strategy and of the baseline coincide when the step is the same
        strategy = sss.taylor("t + x", order=3, x0=1, a=1, b=1, delta=1e-4)
        fixed = baselines.taylor("t + x", order=3, x0=1, a=1, h=float(strategy.h[0]))
        self.assertAlmostEqual(fixed.x[1], strategy.x[1], places=14)

    def test_last_step_is_shortened(self):
        sol = baselines.taylor("x", order=3, x0=1, a=1, h=0.4)
        np.testing.assert_allclose(sol.h, [0.4, 0.4, 0.2])
        self.assertAlmostEqual(sol.t[-1], 1.0)

    def test_order_is_checked(self):
        for bad in (0, 9, 2.5, True, "2"):
            with self.assertRaises(ValueError):
                baselines.taylor("x", order=bad, x0=1, a=1, h=0.1)


class OrderOfConvergenceTests(unittest.TestCase):
    """Halving h divides the global error by about 2 (Euler) and 2^k (Taylor of order k)."""

    @staticmethod
    def _global_error(sol):
        return abs(sol.x[-1] - (2 * math.e - 2))  # x' = t + x, x(0) = 1 at t = 1

    def test_euler_is_first_order(self):
        coarse = self._global_error(baselines.euler("t + x", x0=1, a=1, h=0.02))
        fine = self._global_error(baselines.euler("t + x", x0=1, a=1, h=0.01))
        self.assertAlmostEqual(coarse / fine, 2.0, delta=0.1)

    def test_taylor_order_k(self):
        for k in (1, 2, 3, 4):
            coarse = self._global_error(baselines.taylor("t + x", order=k, x0=1, a=1, h=0.2))
            fine = self._global_error(baselines.taylor("t + x", order=k, x0=1, a=1, h=0.1))
            self.assertAlmostEqual(coarse / fine, 2.0**k, delta=0.15 * 2**k, msg=f"order {k}")

    def test_euler_system_is_first_order(self):
        exact = np.array([math.cos(1), -math.sin(1)])
        errors = [np.linalg.norm(baselines.euler(A=[[0, 1], [-1, 0]], x0=[1, 0], a=1, h=h).x[-1] - exact)
                  for h in (0.01, 0.005)]
        self.assertAlmostEqual(errors[0] / errors[1], 2.0, delta=0.1)


# ----------------------------------------------------------------------------------------
# guaranteed_fixed_step
# ----------------------------------------------------------------------------------------


class GuaranteedStepTests(unittest.TestCase):
    def _run(self, steps, reached_end=True):
        h = np.asarray(steps, dtype=float)
        t = np.concatenate([[0.0], np.cumsum(h)])
        return sss.Solution(method="error_analysis", t=t, x=np.zeros(t.size), h=h,
                            stopped_by_h_min=not reached_end)

    def test_minimum_without_the_last_step(self):
        # the last step (0.01) is only shortened to hit the end of the interval
        self.assertEqual(baselines.guaranteed_fixed_step(self._run([0.5, 0.2, 0.3, 0.01])), 0.2)

    def test_last_step_counts_when_the_run_stopped_early(self):
        self.assertEqual(baselines.guaranteed_fixed_step(self._run([0.5, 0.2, 0.1], reached_end=False)), 0.1)

    def test_single_step(self):
        self.assertEqual(baselines.guaranteed_fixed_step(self._run([1.0])), 1.0)

    def test_errors(self):
        with self.assertRaises(ValueError):
            baselines.guaranteed_fixed_step(self._run([], reached_end=False))
        with self.assertRaises(ValueError):
            baselines.guaranteed_fixed_step(baselines.euler("x", x0=1, a=1, h=0.5))

    def test_on_a_real_strategy_run(self):
        sol = sss.error_analysis("t + x", x0=1, a=1, b=1, delta=1e-3)
        h = baselines.guaranteed_fixed_step(sol)
        self.assertEqual(h, sol.h[:-1].min())
        self.assertLessEqual(h, sol.h.max())


def _vector_field(A, phi, n):
    """Python function (t, y) -> y' for X' = A X + phi(t, X)."""
    xs = _core.STATE_SYMBOLS[:n]
    rhs = sp.Matrix(A) * sp.Matrix(xs) + sp.Matrix([sp.sympify(p, locals={"x": xs[0], **({"y": xs[1]} if n > 1 else {}),
                                                                           **({"z": xs[2]} if n > 2 else {})})
                                                    for p in phi])
    fn = sp.lambdify((_core.TIME_SYMBOL, *xs), rhs, modules="numpy")
    return lambda t, y: np.asarray(fn(t, *y), dtype=float).reshape(-1)


def true_local_errors(rhs, sol):
    """|| exact solution through (t_i, x_i) at t_i + h_i  -  x_{i+1} ||, for every step."""
    errors = []
    for i, step in enumerate(sol.h):
        start = np.atleast_1d(sol.x[i])
        ref = solve_ivp(rhs, (sol.t[i], sol.t[i] + step), start, method="DOP853",
                        rtol=1e-13, atol=1e-15)
        errors.append(np.linalg.norm(ref.y[:, -1] - np.atleast_1d(sol.x[i + 1])))
    return np.asarray(errors)


# The ready-made examples of the web application (strategies/presets.py)
LOGISTIC = dict(f="x*(1-x)", x0=0.1, a=8, b=1)
PENDULUM = dict(A=[[0, 1], [0, -0.2]], phi=["0", "-sin(x)"], x0=[1, 0], a=10, b=1)
SIR = dict(A=[[0, 0, 0], [0, -0.1, 0], [0, 0.1, 0]], phi=["-0.5*x*y", "0.5*x*y", "0"],
           x0=[0.99, 0.01, 0], a=40, b=1)
LOTKA = dict(A=[[1, 0], [0, -0.5]], phi=["-0.5*x*y", "0.25*x*y"], x0=[2, 1], a=5, b=1)


class GuaranteeKeptTests(unittest.TestCase):
    """The fixed-step method with guaranteed_fixed_step never exceeds delta in any step."""

    def _check_scalar(self, strategy_run, delta, fixed_run):
        sol = strategy_run
        self.assertTrue(sol.reached_end)
        h = baselines.guaranteed_fixed_step(sol)
        fixed = fixed_run(h)
        self.assertTrue(fixed.reached_end)
        f = sp.lambdify((_core.TIME_SYMBOL, _core.STATE_SYMBOLS[0]), sp.sympify(LOGISTIC["f"], locals={"x": _core.STATE_SYMBOLS[0]}))
        errors = true_local_errors(lambda t, y: [f(t, y[0])], fixed)
        self.assertLessEqual(errors.max(), delta, f"largest local error {errors.max():.3e} > delta {delta}")
        return errors.max() / delta

    def test_logistic_euler(self):
        delta = 1e-3
        sol = sss.error_analysis(**LOGISTIC, delta=delta)
        self._check_scalar(sol, delta, lambda h: baselines.euler(LOGISTIC["f"], x0=LOGISTIC["x0"], a=LOGISTIC["a"], h=h))

    def test_logistic_taylor(self):
        delta = 1e-4
        for order in (2, 3, 4):
            sol = sss.taylor(**LOGISTIC, order=order, delta=delta)
            self._check_scalar(sol, delta, lambda h: baselines.taylor(
                LOGISTIC["f"], order=order, x0=LOGISTIC["x0"], a=LOGISTIC["a"], h=h))

    def _check_system(self, example, delta, strategy):
        sol = strategy(example["A"], example["x0"], a=example["a"], b=example["b"], delta=delta) \
            if "phi" not in example else \
            sss.nonlinear_system(example["A"], example["phi"], example["x0"], a=example["a"],
                                 b=example["b"], delta=delta)
        self.assertTrue(sol.reached_end)
        h = baselines.guaranteed_fixed_step(sol)
        fixed = baselines.euler(A=example["A"], phi=example.get("phi"), x0=example["x0"], a=example["a"], h=h)
        n = len(example["A"])
        rhs = _vector_field(example["A"], example.get("phi", ["0"] * n), n)
        errors = true_local_errors(rhs, fixed)
        self.assertLessEqual(errors.max(), delta, f"largest local error {errors.max():.3e} > delta {delta}")

    def test_pendulum(self):
        self._check_system(PENDULUM, 1e-3, None)

    def test_sir(self):
        self._check_system(SIR, 1e-2, None)

    def test_lotka_volterra(self):
        self._check_system(LOTKA, 1e-2, None)

    def test_linear_system(self):
        example = dict(A=[[0, 1], [-4, -0.5]], x0=[1, 0], a=10, b=1)
        self._check_system(example, 5e-3, sss.linear_system)


if __name__ == "__main__":
    unittest.main()


class RoundOffAndPlotTests(unittest.TestCase):
    def test_exact_number_of_steps_when_h_is_a_over_n(self):
        self.assertEqual(baselines.euler("-x", x0=1, a=10, h=0.1).steps, 100)
        for a, n in ((10, 10**6), (1, 10**5), (0.3, 3), (7.7, 77)):
            self.assertEqual(len(baselines._step_sizes(a, a / n, 10**7)), n, (a, n))

    def test_a_step_that_does_not_divide_a_gives_a_shorter_last_step(self):
        steps = baselines._step_sizes(1, 0.3, 100)
        self.assertEqual(len(steps), 4)
        self.assertAlmostEqual(steps[-1], 0.1)
        self.assertEqual(baselines._step_sizes(1, 2, 100), [1])

    @unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is not installed")
    def test_step_size_panel_reaches_t_final(self):
        import stepsize_strategies as sss
        import matplotlib.pyplot as plt
        taylor = sss.taylor("t+x", order=3, x0=1, a=1, b=1, delta=1e-3)
        for sol in (sss.picard_error("t**2+x**2", x0=0, a=1, b=2, h_min=1e-5), taylor):
            ax = sol.plot()
            ax_h = ax.figure.axes[1]
            xs = ax_h.lines[0].get_xdata()
            self.assertAlmostEqual(float(xs[-1]), float(sol.t[-1]))
            self.assertEqual(len(xs), sol.steps + 1)
            plt.close("all")
        self.assertEqual(sss.picard_error("t**2+x**2", x0=0, a=1, b=2, h_min=1e-5).steps, 3)
