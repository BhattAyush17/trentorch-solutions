class CircuitBreaker:
    """closed -> open after consecutive failures -> half_open after cooldown -> closed on success."""

    def __init__(self, failure_threshold: int, cooldown: float) -> None:
        if failure_threshold <= 0:
            raise ValueError("failure_threshold must be > 0")
        if cooldown < 0:
            raise ValueError("cooldown must be >= 0")

        self.failure_threshold = failure_threshold
        self.cooldown = cooldown
        self.state = "closed"
        self._consecutive_failures = 0
        self._opened_at: float | None = None
        self._probe_in_flight = False

    def allow(self, now: float) -> bool:
        """May a call be attempted at time `now`?"""
        if self.state == "closed":
            return True

        if self.state == "open":
            if self._opened_at is not None and (now - self._opened_at) >= self.cooldown:
                self.state = "half_open"
                self._probe_in_flight = True
                return True
            return False

        # half_open: allow only one probe call until it resolves
        if not self._probe_in_flight:
            self._probe_in_flight = True
            return True
        return False

    def record_success(self, now: float) -> None:
        """Reset failures and close the breaker on success."""
        self.state = "closed"
        self._consecutive_failures = 0
        self._opened_at = None
        self._probe_in_flight = False

    def record_failure(self, now: float) -> None:
        """Track failures and open the breaker when threshold is reached (or on half-open failure)."""
        if self.state == "half_open":
            self.state = "open"
            self._opened_at = now
            self._probe_in_flight = False
            return

        if self.state == "closed":
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.failure_threshold:
                self.state = "open"
                self._opened_at = now
