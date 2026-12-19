# One-Hot Encode Categories

Beginner | problemset | data-stats-for-ds | data-cleaning

Convert categorical labels into a binary indicator matrix with one column per category, in the order given by `categories`.

Implement `solve(values, categories)`.

**Returns.** Return an integer NumPy array of shape `(len(values), len(categories))`. A label that is not in `categories` raises `KeyError`.

### Examples

**Example 1**

Input:

```python
solve(['a', 'c', 'b'], ['a', 'b', 'c'])
```

Output:

```text
[[1, 0, 0], [0, 0, 1], [0, 1, 0]]
```

**Example 2**

Input:

```python
solve(['x', 'x'], ['x', 'y'])
```

Output:

```text
[[1, 0], [1, 0]]
```
