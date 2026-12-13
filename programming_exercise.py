"""Numerical solutions for the norms and numerical derivatives exercise."""

from __future__ import annotations

from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
VectorFunction = Callable[[FloatArray], ArrayLike]

_W = np.array([[1.0, 2.0], [-1.0, 1.0]])
_B = np.array([-3.0, 0.0])


def numerical_jacobian(
    F: VectorFunction, x: ArrayLike, h: float = 1e-6
) -> FloatArray:
    """Approximate the Jacobian of F at x using column-wise central differences."""
    point = np.asarray(x, dtype=float)
    if point.ndim != 1:
        raise ValueError("x must be a one-dimensional vector")
    if not np.isfinite(point).all():
        raise ValueError("x must contain only finite values")
    if not np.isfinite(h) or h <= 0:
        raise ValueError("h must be a finite positive number")

    def evaluate(argument: FloatArray) -> FloatArray:
        result = np.asarray(F(argument), dtype=float)
        if result.ndim == 0:
            result = result.reshape(1)
        if result.ndim != 1:
            raise ValueError("F(x) must be a scalar or one-dimensional vector")
        if not np.isfinite(result).all():
            raise ValueError("F(x) must contain only finite values")
        return result

    output_size = evaluate(point).size
    jacobian = np.empty((output_size, point.size), dtype=float)
    for column in range(point.size):
        offset = np.zeros_like(point)
        offset[column] = h
        positive = evaluate(point + offset)
        negative = evaluate(point - offset)
        if positive.size != output_size or negative.size != output_size:
            raise ValueError("F(x) must return the same output size for every input")
        jacobian[:, column] = (positive - negative) / (2.0 * h)
    return jacobian


def sigmoid(z: ArrayLike) -> FloatArray:
    """Evaluate the logistic sigmoid stably for scalar or array inputs."""
    values = np.asarray(z, dtype=float)
    return np.exp(-np.logaddexp(0.0, -values))


def problem7a(point: ArrayLike) -> FloatArray:
    """F(x, y) = (x + y**2, x*y)."""
    x, y = np.asarray(point, dtype=float)
    return np.array([x + y**2, x * y])


def problem7a_jacobian(point: ArrayLike) -> FloatArray:
    x, y = np.asarray(point, dtype=float)
    return np.array([[1.0, 2.0 * y], [y, x]])


def problem7c(point: ArrayLike) -> FloatArray:
    """Evaluate the sigmoid layer from Problem 7(c)."""
    vector = np.asarray(point, dtype=float)
    return sigmoid(_W @ vector + _B)


def problem7c_jacobian(point: ArrayLike) -> FloatArray:
    activations = problem7c(point)
    return (activations * (1.0 - activations))[:, np.newaxis] * _W


def problem8c_loss(w: ArrayLike, x: ArrayLike, y: float) -> float:
    probability = float(sigmoid(np.dot(w, x)))
    return float((probability - y) ** 2)


def problem8c_gradient(w: ArrayLike, x: ArrayLike, y: float) -> FloatArray:
    vector = np.asarray(x, dtype=float)
    probability = float(sigmoid(np.dot(w, vector)))
    return 2.0 * (probability - y) * probability * (1.0 - probability) * vector


def norm_sample_statistics(sample_count: int = 10_000) -> dict[str, tuple[float, float]]:
    """Return sampled min/max values of the 1- and infinity-norms of unit vectors."""
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    theta = np.linspace(0.0, 2.0 * np.pi, sample_count, endpoint=False)
    unit_vectors = np.column_stack((np.cos(theta), np.sin(theta)))
    one_norms = np.linalg.norm(unit_vectors, ord=1, axis=1)
    infinity_norms = np.linalg.norm(unit_vectors, ord=np.inf, axis=1)
    return {
        "l1": (float(one_norms.min()), float(one_norms.max())),
        "linf": (float(infinity_norms.min()), float(infinity_norms.max())),
    }


def plot_norm_unit_balls() -> None:
    theta = np.linspace(0.0, 2.0 * np.pi, 1_000)
    circle = np.column_stack((np.cos(theta), np.sin(theta)))
    l1_boundary = circle / np.abs(circle).sum(axis=1, keepdims=True)
    linf_boundary = circle / np.abs(circle).max(axis=1, keepdims=True)

    _, axes = plt.subplots()
    axes.plot(l1_boundary[:, 0], l1_boundary[:, 1], label=r"$\|x\|_1=1$")
    axes.plot(circle[:, 0], circle[:, 1], label=r"$\|x\|_2=1$")
    axes.plot(linf_boundary[:, 0], linf_boundary[:, 1], label=r"$\|x\|_\infty=1$")
    axes.set_aspect("equal", adjustable="box")
    axes.set_xlabel("$x_1$")
    axes.set_ylabel("$x_2$")
    axes.set_title("Unit balls in $\\mathbb{R}^2$")
    axes.grid(True, alpha=0.3)
    axes.legend()


def check_jacobians(sample_count: int = 5, seed: int = 2026) -> dict[str, float]:
    """Compare numerical derivatives with exact derivatives at reproducible samples."""
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    rng = np.random.default_rng(seed)
    errors = {"Problem 7(a)": 0.0, "Problem 7(c)": 0.0, "Problem 8(c)": 0.0}

    for _ in range(sample_count):
        point = rng.normal(size=2)
        analytic = problem7a_jacobian(point)
        numeric = numerical_jacobian(problem7a, point)
        errors["Problem 7(a)"] = max(
            errors["Problem 7(a)"],
            float(np.max(np.abs(numeric - analytic))),
        )

        point = rng.normal(size=2)
        analytic = problem7c_jacobian(point)
        numeric = numerical_jacobian(problem7c, point)
        errors["Problem 7(c)"] = max(
            errors["Problem 7(c)"],
            float(np.max(np.abs(numeric - analytic))),
        )

        w = rng.normal(size=2)
        x = rng.normal(size=2)
        y = float(rng.integers(0, 2))
        loss_as_vector = lambda candidate: np.array([problem8c_loss(candidate, x, y)])
        numerical_gradient = numerical_jacobian(loss_as_vector, w)[0]
        analytic_gradient = problem8c_gradient(w, x, y)
        errors["Problem 8(c)"] = max(
            errors["Problem 8(c)"],
            float(np.max(np.abs(numerical_gradient - analytic_gradient))),
        )
    return errors


def finite_difference_errors() -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return h values and forward/central derivative errors for u(x) = x**3 at 1."""
    steps = np.logspace(-1, -12, 12)
    exact_derivative = 3.0
    forward = (np.power(1.0 + steps, 3) - 1.0) / steps
    central = (np.power(1.0 + steps, 3) - np.power(1.0 - steps, 3)) / (2.0 * steps)
    return steps, np.abs(forward - exact_derivative), np.abs(central - exact_derivative)


def plot_finite_difference_errors() -> tuple[float, float]:
    steps, forward_error, central_error = finite_difference_errors()
    _, axes = plt.subplots()
    axes.loglog(steps, forward_error, "o-", label="Forward difference")
    axes.loglog(steps, central_error, "s-", label="Central difference")
    axes.set_xlabel("Step size h")
    axes.set_ylabel("Absolute error")
    axes.set_title("Derivative errors for $u(x)=x^3$ at $x=1$")
    axes.grid(True, which="both", alpha=0.3)
    axes.legend()

    forward_slope = float(np.polyfit(np.log(steps[:5]), np.log(forward_error[:5]), 1)[0])
    central_slope = float(np.polyfit(np.log(steps[:5]), np.log(central_error[:5]), 1)[0])
    return forward_slope, central_slope


def main() -> None:
    print("Sampled norm minima and maxima (10,000 unit vectors):")
    for name, (minimum, maximum) in norm_sample_statistics().items():
        print(f"  {name}: min={minimum:.12g}, max={maximum:.12g}")
    print(
        "Theoretical ranges: 1 <= ||u||_1 <= sqrt(2), "
        "1/sqrt(2) <= ||u||_infinity <= 1"
    )

    print("Largest absolute derivative errors over five random samples:")
    for name, error in check_jacobians().items():
        print(f"  {name}: {error:.6g}")

    fixed_gradient = problem8c_gradient([1.0, -0.5], [1.0, 2.0], 1.0)
    print(f"Problem 8(c) gradient at the stated point: {fixed_gradient}")

    forward_slope, central_slope = plot_finite_difference_errors()
    steps, forward_errors, central_errors = finite_difference_errors()
    print("Finite-difference errors (h, forward, central):")
    for step, forward_error, central_error in zip(
        steps, forward_errors, central_errors, strict=True
    ):
        print(f"  {step:.0e}: {forward_error:.6g}, {central_error:.6g}")
    print(
        "Log-log slopes over h=1e-1,...,1e-5 "
        f"(expected about 1 and 2): {forward_slope:.4f}, {central_slope:.4f}"
    )
    print("For very small h, roundoff and cancellation dominate the truncation error.")

    plot_norm_unit_balls()
    plt.show()


if __name__ == "__main__":
    main()
