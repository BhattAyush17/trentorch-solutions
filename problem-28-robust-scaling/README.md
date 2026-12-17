# Robust Scaling

Beginner | problemset | data-stats-for-ds | data-cleaning

Scale each feature (column) by centering it at its median and dividing by its interquartile range $Q_3-Q_1$ (quartiles use linear interpolation).

Implement `solve(X)`.

**Returns.** Return a NumPy array of the same shape. A column whose interquartile range is zero maps to all zeros.

### Examples

**Example 1**

Input:

```python
solve([[1.0], [2.0], [3.0], [4.0]])
```

Output:

```text
[[-1.0], [-0.333333], [0.333333], [1.0]]
```

**Example 2**

Input:

```python
solve([[0.0], [0.0], [0.0], [9.0]])
```

Output:

```text
[[0.0], [0.0], [0.0], [4.0]]
```
