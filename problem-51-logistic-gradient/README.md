# Logistic Gradient

Beginner | problemset | classical-ml | logistic-regression

Compute the gradient of the mean logistic (cross-entropy) loss for a linear model with weights `w`, evaluated at bias $b=0$. The prediction is $p=\sigma(Xw)$ and the labels `y` are 0/1.

Implement `solve(X,y,w)`.

**Returns.** Return a tuple `(grad_w, grad_b)`: a NumPy vector with one entry per feature, and a float. Both are averaged over the $n$ rows.

### Examples

**Example 1**

Input:

```python
solve([[1.0, 2.0], [3.0, 4.0]], [1, 0], [0.0, 0.0])
```

Output:

```text
([0.5, 0.5], 0.0)
```

**Example 2**

Input:

```python
solve([[1.0], [2.0], [3.0]], [0, 1, 1], [0.5])
```

Output:

```text
([-0.154233], 0.057031)
```
