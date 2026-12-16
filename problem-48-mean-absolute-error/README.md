# Mean Absolute Error

Advanced | problemset | classical-ml | metrics

Compute the mean absolute error between aligned arrays of true targets and predictions.

Implement `solve(y_true, y_pred)`.

**Returns.** Return a non-negative Python float, $0$ for a perfect prediction.

### Examples

**Example 1**

Input:

```python
solve([3.0, -0.5, 2.0, 7.0], [2.5, 0.0, 2.0, 8.0])
```

Output:

```text
0.5
```

**Example 2**

Input:

```python
solve([0.0, 0.0], [10.0, -10.0])
```

Output:

```text
10.0
```
