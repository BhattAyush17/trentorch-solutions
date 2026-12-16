# Linear SVM Hinge Loss

Intermediate | problemset | classical-ml | svm

Compute the mean hinge loss of a linear classifier. Labels `y` are in $\{-1,+1\}$ and `scores` are the real-valued model outputs.

Implement `solve(y,scores)`.

**Returns.** Return a non-negative Python float $\;\frac1n\sum_i\max(0,\,1-y_is_i)$.

### Examples

**Example 1**

Input:

```python
solve([1, -1, 1], [1.0, -1.0, -1.0])
```

Output:

```text
0.666667
```

**Example 2**

Input:

```python
solve([1, -1], [3.0, -0.5])
```

Output:

```text
0.25
```
