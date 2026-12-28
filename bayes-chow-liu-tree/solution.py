import numpy as np


def mutual_information(a: np.ndarray, b: np.ndarray) -> float:
    """
    Empirical mutual information in bits between two discrete 1-D arrays.
    Raise ValueError if the inputs are not 1-D with the same length.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    if a.ndim != 1 or b.ndim != 1 or a.shape[0] != b.shape[0]:
        raise ValueError("Inputs must be 1-D arrays with the same length.")

    n = a.shape[0]
    if n == 0:
        return 0.0

    _, a_idx = np.unique(a, return_inverse=True)
    _, b_idx = np.unique(b, return_inverse=True)

    r_a = int(a_idx.max()) + 1
    r_b = int(b_idx.max()) + 1

    joint_counts = np.bincount(a_idx * r_b + b_idx, minlength=r_a * r_b).reshape(r_a, r_b)
    p_ab = joint_counts / n
    p_a = p_ab.sum(axis=1, keepdims=True)
    p_b = p_ab.sum(axis=0, keepdims=True)

    nz = p_ab > 0
    denom = p_a @ p_b
    mi = np.sum(p_ab[nz] * np.log2(p_ab[nz] / denom[nz]))
    return float(max(0.0, mi))


def chow_liu_tree(X: np.ndarray) -> list[tuple[int, int]]:
    """
    Maximum spanning tree over the columns of X, weighted by mutual information.
    Return sorted (i, j) tuples with i < j. Raise ValueError if X is not 2-D.
    """
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D array.")

    _, d = X.shape
    if d <= 1:
        return []

    # Candidate edges: (weight, i, j) with i < j.
    # Negate weight so we can reuse standard min-spanning-tree logic via sorting descending.
    edges: list[tuple[float, int, int]] = []
    for i in range(d):
        for j in range(i + 1, d):
            w = mutual_information(X[:, i], X[:, j])
            edges.append((w, i, j))

    edges.sort(key=lambda e: (-e[0], e[1], e[2]))

    parent = list(range(d))
    rank = [0] * d

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> bool:
        rx, ry = find(x), find(y)
        if rx == ry:
            return False
        if rank[rx] < rank[ry]:
            parent[rx] = ry
        elif rank[rx] > rank[ry]:
            parent[ry] = rx
        else:
            parent[ry] = rx
            rank[rx] += 1
        return True

    tree_edges: list[tuple[int, int]] = []
    for _, i, j in edges:
        if union(i, j):
            tree_edges.append((i, j))
            if len(tree_edges) == d - 1:
                break

    tree_edges.sort()
    return tree_edges
