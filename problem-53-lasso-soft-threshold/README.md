# Lasso Soft Threshold

Intermediate | problemset | classical-ml | regularization

Apply the soft-thresholding operator used by one coordinate-descent step of the lasso: shrink the value `z` toward zero by `lam`, and set it to exactly zero if $|z|\le\lambda$.

Implement `solve(z,lam)`.

**Returns.** Return the shrunken value as a float (`0.0` when it is thresholded away). `lam` must be non-negative.

### Examples

**Example 1**

Input:

```python
solve(3.0, 1.0)
```

Output:

```text
2.0
```

**Example 2**

Input:

```python
solve(-2.5, 1.0)
```

Output:

```text
-1.5
```

**Example 3**

Input:

```python
solve(0.4, 1.0)
```

Output:

```text
0.0
```
