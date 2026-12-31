# Linear Layer Forward

Intermediate | problemset | dl-core | forward-pass

Compute the forward pass of a dense (fully connected) layer for a batch: $Y=XW+b$, where `X` is $n\times d_{in}$, `W` is $d_{in}\times d_{out}$ and `b` has length $d_{out}$.

Implement `solve(X,W,b)`.

**Returns.** Return an $n\times d_{out}$ NumPy array.

### Examples

**Example 1**

Input:

```python
solve([[1.0, 2.0]], [[1.0, 0.0], [0.0, 1.0]], [0.0, 0.0])
```

Output:

```text
[[1.0, 2.0]]
```

**Example 2**

Input:

```python
solve([[1.0, 2.0], [3.0, 4.0]], [[1.0], [1.0]], [0.5])
```

Output:

```text
[[3.5], [7.5]]
```
