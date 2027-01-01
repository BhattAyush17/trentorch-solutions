# Gini Impurity

Advanced | problemset | classical-ml-trees-ensembles | decision-trees

Compute the Gini impurity of a node from its class counts.

Implement `solve(counts)`.

**Returns.** Return a float in $[0,1)$. Counts must be non-negative (otherwise `ValueError`). A node with no samples at all has impurity `0.0`.

### Examples

**Example 1**

Input:

```python
solve([2, 2])
```

Output:

```text
0.5
```

**Example 2**

Input:

```python
solve([5, 0, 0])
```

Output:

```text
0.0
```

**Example 3**

Input:

```python
solve([1, 1, 1, 1])
```

Output:

```text
0.75
```
