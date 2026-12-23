# Min-Max Scaling

Beginner | problemset | data-stats-for-ds | data-cleaning

Scale each feature (column) of a matrix into $[0, 1]$ using that column's minimum and maximum.

Implement `solve(X)`.

**Returns.** Return a NumPy array of the same shape. A constant column has no range, so it maps to all zeros.

### Examples

**Example 1**

Input:

```python
solve([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
```

Output:

```text
[[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]]
```

**Example 2**

Input:

```python
solve([[5.0], [5.0]])
```

Output:

```text
[[0.0], [0.0]]
```
