"""Market-data access with caching, per-call error isolation, secret redaction and a system-fault breaker."""
import collections, time
from .config import redact


class DataFeed:
    def __init__(self, engine, ttl=90, clock=time.time, max_fail_ratio=0.5, min_requests=20):
        self.E, self.ttl, self.clock = engine, ttl, clock
        self.max_fail_ratio, self.min_requests = max_fail_ratio, min_requests
        self.cache, self.errors = {}, collections.Counter()
        self.requests = self.failures = 0

    def new_cycle(self):
        self.requests = self.failures = 0
        self.errors.clear()
        now = self.clock()
        self.cache = {k: v for k, v in self.cache.items() if now - v[0] < self.ttl}

    def klines(self, item, interval, limit=250):
        key = (item["src"], item["symbol"], interval, limit)
        hit = self.cache.get(key)
        if hit and self.clock() - hit[0] < self.ttl:
            return hit[1], None
        self.requests += 1
        try:
            df = self.E.klines(item, interval, limit)
        except Exception as exc:
            self.failures += 1
            err = redact(f"{type(exc).__name__}: {exc}")[:160]
            self.errors[err] += 1
            return None, err
        self.cache[key] = (self.clock(), df)
        return df, None

    def depth_levels(self, item):
        """Order-book levels (bids, asks) or None. Public endpoints only."""
        try:
            E = self.E
            if item["src"] == "spot":
                d = E.get(f"{E.SPOT}/api/v3/depth", {"symbol": item["symbol"], "limit": 100})
            else:
                d = E.get(f"{E.ALPHA}/alpha-trade/depth", {"symbol": item["symbol"], "limit": 100})["data"]
            bids = [(float(p), float(q)) for p, q in (d.get("bids") or []) if float(p) > 0 and float(q) > 0]
            asks = [(float(p), float(q)) for p, q in (d.get("asks") or []) if float(p) > 0 and float(q) > 0]
            return (bids, asks) if bids and asks else None
        except Exception:
            return None

    def fault(self):
        """True when too many requests failed this cycle -> the bot must not issue recommendations."""
        return self.requests >= self.min_requests and self.failures / max(1, self.requests) > self.max_fail_ratio
