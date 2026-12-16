# Ridge Objective

Beginner | problemset | classical-ml | regularization

Evaluate the ridge-regression objective: the mean squared prediction error plus $\lambda$ times the squared L2 norm of the weights. The intercept `b` is **not** penalised.

Implement `solve(X, y, w, b, lam)`.

**Returns.** Return a Python float $\;\frac1n\sum_i(x_i^\top w+b-y_i)^2+\lambda\|w\|_2^2$.

### Examples

**Example 1**

Input:

```python
solve([[1.0, 0.0], [0.0, 1.0]], [1.0, 2.0], [1.0, 1.0], 0.0, 0.5)
```

Output:

```text
1.5
```

**Example 2**

Input:

```python
solve([[2.0], [4.0]], [1.0, 2.0], [0.5], 0.0, 10.0)
```

Output:

```text
2.5
```
