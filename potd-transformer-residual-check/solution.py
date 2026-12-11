from typing import List, Tuple


def transformer_residual_check(
    x: Tuple[float, float],
    gamma1: Tuple[float, float],
    beta1: Tuple[float, float],
    eps1: float,
    a_matrix: Tuple[Tuple[float, float], Tuple[float, float]],
    c: Tuple[float, float],
    gamma2: Tuple[float, float],
    beta2: Tuple[float, float],
    eps2: float,
    f_matrix: Tuple[Tuple[float, float], Tuple[float, float]],
    d: Tuple[float, float],
) -> List[float]:
    """
    All vectors have length 2. LN(v) uses population variance of v's two
    elements: gamma*(v-mean)/sqrt(var+eps)+beta, elementwise.
    a(v) = A@v + c, f(v) = F@v + d (2x2 matrices, row-major).

    u = x + a(LN(x, gamma1, beta1, eps1))
    y = u + f(LN(u, gamma2, beta2, eps2))
    Return y as [y0, y1].
    """
    # TODO: normalize x (not u) before attention; normalize u (not x) before FFN.
    def layer_norm(v, gamma, beta, eps):
        mean = sum(v) / 2

        variance = sum((value - mean) ** 2 for value in v) / 2

        normalized = [
            (value - mean) / math.sqrt(variance + eps)
            for value in v
        ]

        return [
            gamma[i] * normalized[i] + beta[i]
            for i in range(2)
        ]

    
    norm_x = layer_norm(x, gamma1, beta1, eps1)

    
    attention = [
        a_matrix[i][0] * norm_x[0]
        + a_matrix[i][1] * norm_x[1]
        + c[i]
        for i in range(2)
    ]

    
    u = [x[i] + attention[i] for i in range(2)]

    
    norm_u = layer_norm(u, gamma2, beta2, eps2)


    ff = [
        f_matrix[i][0] * norm_u[0]
        + f_matrix[i][1] * norm_u[1]
        + d[i]
        for i in range(2)
    ]

  
    y = [u[i] + ff[i] for i in range(2)]

    return y
    pass
