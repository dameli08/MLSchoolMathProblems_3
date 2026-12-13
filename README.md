# Programming exercise: norms and numerical derivatives

This solution uses NumPy and Matplotlib to cover all parts of the exercise.

## Run

```powershell
python -m pip install -r requirements.txt
python -m unittest -v
python programming_exercise.py
```

The script plots the three unit balls together and the forward/central
finite-difference errors on log-log axes. It also prints the sampled norm
extrema, the largest absolute derivative-check error for each requested
problem, and the estimated log-log slopes.

## Results and interpretation

For 10,000 equally spaced unit vectors, the sampled extrema attain the
theoretical bounds: `1 <= ||u||_1 <= sqrt(2)` and
`1/sqrt(2) <= ||u||_infinity <= 1`. The numerical Jacobian uses a centered
perturbation of one input coordinate at a time. Its checks use five
reproducible random points for each of Problems 7(a), 7(c), and 8(c).
At the stated point in Problem 8(c), the gradient is `(-0.25, -0.5)`.

For `u(x) = x^3` at `x = 1`, the forward difference has first-order
truncation error, so its log-log slope approaches 1. The central difference
has second-order truncation error, giving a slope near 2. At very small
steps, floating-point roundoff is amplified when nearly equal function
values are subtracted and the result is divided by `h`; this eventually
overwhelms the truncation error, so the plotted errors rise again.
