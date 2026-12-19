# Mean Imputation

Advanced | problemset | data-stats-for-ds | data-cleaning

Replace the missing (`NaN`) entries of a numeric vector with the mean of the observed entries.

Implement `solve(x)`.

**Returns.** Return a new NumPy array; the input is not modified.

### Examples

**Example 1**

Input:

```python
solve([1.0, np.nan, 3.0])
```

Output:

```text
[1.0, 2.0, 3.0]
```

**Example 2**

Input:

```python
solve([np.nan, 4.0, 6.0, np.nan])
```

Output:

```text
[5.0, 4.0, 6.0, 5.0]
```
