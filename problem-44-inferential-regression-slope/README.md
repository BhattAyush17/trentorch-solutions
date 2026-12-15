# Inferential Regression Slope

Intermediate | problemset | data-stats-for-ds | regression-for-inference

Fit a straight line $y=\text{slope}\cdot x+\text{intercept}$ to paired data by ordinary least squares. `x` and `y` must have the same length.

Implement `solve(x,y)`.

**Returns.** Return a tuple `(slope, intercept)` of floats. A different length raises `ValueError`. If all `x` values are equal the slope is undefined.

### Examples

**Example 1**

Input:

```python
solve([1.0, 2.0, 3.0], [2.0, 4.0, 5.0])
```

Output:

```text
(1.5, 0.666667)
```

**Example 2**

Input:

```python
solve([0.0, 1.0, 2.0, 3.0], [1.0, 3.0, 5.0, 7.0])
```

Output:

```text
(2.0, 1.0)
```
