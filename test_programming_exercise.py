import unittest

import numpy as np

from programming_exercise import (
    check_jacobians,
    finite_difference_errors,
    numerical_jacobian,
    norm_sample_statistics,
    problem7a,
    problem7a_jacobian,
    problem8c_gradient,
)


class NumericalJacobianTests(unittest.TestCase):
    def test_jacobian_matches_problem7a_derivative(self) -> None:
        point = np.array([1.2, -0.7])
        np.testing.assert_allclose(
            numerical_jacobian(problem7a, point),
            problem7a_jacobian(point),
            rtol=1e-8,
            atol=1e-8,
        )

    def test_scalar_function_returns_one_row(self) -> None:
        jacobian = numerical_jacobian(lambda x: x[0] ** 2 + 3.0 * x[1], [2.0, 4.0])
        np.testing.assert_allclose(jacobian, [[4.0, 3.0]], rtol=1e-8, atol=1e-8)

    def test_invalid_input_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            numerical_jacobian(lambda x: x, [1.0], h=0.0)
        with self.assertRaises(ValueError):
            numerical_jacobian(lambda x: x, [[1.0]])


class ExerciseChecks(unittest.TestCase):
    def test_norm_sampling_matches_theoretical_extrema(self) -> None:
        statistics = norm_sample_statistics()
        self.assertAlmostEqual(statistics["l1"][0], 1.0)
        self.assertAlmostEqual(statistics["l1"][1], np.sqrt(2.0))
        self.assertAlmostEqual(statistics["linf"][0], 1.0 / np.sqrt(2.0))
        self.assertAlmostEqual(statistics["linf"][1], 1.0)

    def test_random_derivative_checks_are_accurate(self) -> None:
        errors = check_jacobians()
        self.assertEqual(len(errors), 3)
        self.assertTrue(all(error < 1e-7 for error in errors.values()), errors)

    def test_problem8c_gradient_at_stated_point(self) -> None:
        np.testing.assert_allclose(
            problem8c_gradient([1.0, -0.5], [1.0, 2.0], 1.0),
            [-0.25, -0.5],
            atol=1e-15,
        )

    def test_finite_difference_truncation_orders(self) -> None:
        steps, forward, central = finite_difference_errors()
        forward_slope = np.polyfit(np.log(steps[:5]), np.log(forward[:5]), 1)[0]
        central_slope = np.polyfit(np.log(steps[:5]), np.log(central[:5]), 1)[0]
        self.assertAlmostEqual(forward_slope, 1.0, delta=0.1)
        self.assertAlmostEqual(central_slope, 2.0, delta=0.1)
        self.assertGreater(forward[-1], forward[0] * 1e-8)
        self.assertGreater(central[-1], central[0] * 1e-8)


if __name__ == "__main__":
    unittest.main()
