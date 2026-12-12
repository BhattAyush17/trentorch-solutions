# Two-Sample Difference in Means

Advanced | problemset | data-stats-for-ds | hypothesis-testing

Compute the observed difference between the means of two samples, $\bar a-\bar b$. The samples may have different lengths.

Implement `solve(a, b)`.

**Returns.** Return the difference as a Python float (positive when `a` has the larger mean).

### Examples

**Example 1**

Input:

```python
solve([5.0, 6.0, 7.0], [1.0, 2.0, 3.0])
```

Output:

```text
4.0
```

**Example 2**

Input:

```python
solve([1.0, 2.0], [3.0, 4.0, 5.0, 6.0])
```

Output:

```text
-3.0
```
