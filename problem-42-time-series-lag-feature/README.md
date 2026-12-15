# Time-Series Lag Feature

Intermediate | problemset | data-stats-for-ds | time-series

Build a one-step lag feature from an ordered, non-empty numeric series: position $t$ holds the value from position $t-1$, and position $0$ has no predecessor so it is `NaN`.

Implement `solve(x)`.

**Returns.** Return a float NumPy array of the same length as the input.

### Examples

**Example 1**

Input:

```python
solve([10.0, 20.0, 30.0, 40.0])
```

Output:

```text
[nan, 10.0, 20.0, 30.0]
```

**Example 2**

Input:

```python
solve([7.0])
```

Output:

```text
[nan]
```
