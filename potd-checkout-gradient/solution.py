from typing import List, Tuple


def checkout_gradient(
    logits: List[float], labels: List[int]
) -> Tuple[float, List[float]]:
    """
    logits: raw model outputs z_i. labels: binary targets y_i.

    p_i = sigmoid(z_i), computed with a numerically stable formula.
    mean_loss = -(1/n) * sum(y_i*log(p_i) + (1-y_i)*log(1-p_i)), using a
    stable log-sigmoid / softplus form (never raw log(sigmoid(z))).
    gradients_i = (p_i - y_i) / n, applied once (never chained through
    the sigmoid derivative a second time).
    Return (mean_loss, gradients).
    """
    # TODO: compute stable loss and the closed-form gradient (p_i - y_i)/n.
    n = len(logits)

    if n == 0:
        raise ValueError("logits cannot be empty")

    if len(logits) != len(labels):
        raise ValueError("logits and labels must have equal lengths")

    if any(y not in (0, 1) for y in labels):
        raise ValueError("labels must be binary (0 or 1)")

    mean_loss = 0.0
    gradients = []

    for z, y in zip(logits, labels):

    
        if z >= 0:
            p = 1 / (1 + math.exp(-z))
        else:
            exp_z = math.exp(z)
            p = exp_z / (1 + exp_z)

       
        loss = max(z, 0) - z * y + math.log1p(math.exp(-abs(z)))

        mean_loss += loss

        
        gradients.append((p - y) / n)

    mean_loss /= n

    return mean_loss, gradients
    pass
