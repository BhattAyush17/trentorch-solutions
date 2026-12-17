# Z-Score Scaling

Beginner | problemset | data-stats-for-ds | data-cleaning

Standardize each feature (column) to zero mean and unit variance using the population standard deviation.

Implement `solve(X)`.

**Returns.** Return a NumPy array of the same shape. A constant column has zero spread, so it maps to all zeros.

### Examples

**Example 1**

Input:

```python
solve([[1.0], [2.0], [3.0]])
```

Output:

```text
[[-1.224745], [0.0], [1.224745]]
```

**Example 2**

Input:

```python
solve([[4.0], [4.0]])
```

Output:

```text
[[0.0], [0.0]]
```
