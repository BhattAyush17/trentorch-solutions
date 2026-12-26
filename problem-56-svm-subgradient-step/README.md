# SVM Subgradient Step

Intermediate | problemset | classical-ml | svm

Perform one linear-SVM subgradient step on the weights `w`. The objective is $\tfrac12\|w\|^2+\text{reg}\sum_i\max(0,\,1-y_i\,w\!\cdot\!x_i)$ with labels in $\{-1,+1\}$ and no bias. Examples whose margin $y_i\,w\!\cdot\!x_i$ is at least 1 contribute nothing to the hinge part.

Implement `solve(X, y, w, lr, reg)`.

**Returns.** Return the updated weights $w-\text{lr}\cdot g$ as a NumPy array, where $g=w-\text{reg}\sum_{i:\,y_iw\cdot x_i<1}y_ix_i$. The input `w` is not modified.

### Examples

**Example 1**

Input:

```python
solve([[1.0, 0.0], [0.0, 1.0]], [1, -1], [0.0, 0.0], 0.1, 1.0)
```

Output:

```text
[0.1, -0.1]
```

**Example 2**

Input:

```python
solve([[2.0, 0.0]], [1], [1.0, 0.0], 0.1, 1.0)
```

Output:

```text
[0.9, 0.0]
```
