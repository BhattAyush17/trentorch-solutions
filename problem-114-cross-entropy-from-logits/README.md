# Cross-Entropy from Logits

Intermediate | problemset | dl-core | loss-functions

Compute the categorical cross-entropy loss of one example from its raw logits and the index of the true class, using the log-sum-exp trick for stability.

Implement `solve(logits, target)`.

**Returns.** Return a non-negative float: $\log\sum_j e^{z_j}-z_{\text{target}}$.

### Examples

**Example 1**

Input:

```python
solve([1.0, 2.0, 3.0], 2)
```

Output:

```text
0.407606
```

**Example 2**

Input:

```python
solve([5.0], 0)
```

Output:

```text
0.0
```

**Example 3**

Input:

```python
solve([1000.0, 0.0], 0)
```

Output:

```text
0.0
```
