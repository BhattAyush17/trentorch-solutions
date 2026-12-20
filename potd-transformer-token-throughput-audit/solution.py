from typing import Tuple


def transformer_token_throughput_audit(
    b: int, t: int, a: float, c: float
) -> Tuple[float, float, float]:
    """
    b: batch size. t: tokens per request. a: fixed overhead per batch
    (ms). c: per-token processing cost per request (ms).

    batch_latency = a + c*b*t
    avg_latency_per_request = batch_latency / b
    throughput_rps = 1000*b / batch_latency
    Return (batch_latency, avg_latency_per_request, throughput_rps).
    """
    if b <= 0:
        raise ValueError("Batch size 'b' must be greater than 0.")

    batch_latency = float(a + c * b * t)
    if batch_latency <= 0:
        raise ValueError("Computed batch_latency must be greater than 0.")

    avg_latency_per_request = batch_latency / b
    throughput_rps = (1000.0 * b) / batch_latency

    return (batch_latency, avg_latency_per_request, throughput_rps)
