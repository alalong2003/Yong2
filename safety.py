"""Safety: recommendation-only. (1) static scan of the project for trading/withdrawal/margin/futures endpoints and
(2) a runtime HTTP guard: only GET is allowed, except POST to api.telegram.org (alerts). No API keys are needed:
all market data comes from PUBLIC endpoints."""
import os, re
from urllib.parse import urlparse

FORBIDDEN = [r"api/v3/order", r"order/test", r"newOrder", r"/sapi/", r"/fapi/", r"/dapi/", r"/papi/", r"withdraw",
             r"X-MBX-APIKEY", r"signature=", r"/margin/", r"marginType", r"setLeverage", r"/allOrders", r"cancelOrder"]
ALLOWED_POST_HOSTS = {"api.telegram.org"}
_RX = re.compile("|".join(FORBIDDEN), re.I)


class TradingForbidden(RuntimeError):
    pass


def scan_source(paths, skip=("safety.py",)):
    findings = []
    for root in paths:
        files = [root] if os.path.isfile(root) else [os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs if f.endswith(".py")]
        for p in files:
            if os.path.basename(p) in skip or "/tests/" in p.replace("\\", "/"):
                continue
            for n, line in enumerate(open(p, encoding="utf-8", errors="ignore"), 1):
                if line.lstrip().startswith("#"):
                    continue
                m = _RX.search(line)
                if m:
                    findings.append((p, n, m.group(0)))
    return findings


def check_request(method, url, params=None, headers=None):
    u = urlparse(url)
    if method.upper() != "GET" and u.hostname not in ALLOWED_POST_HOSTS:
        raise TradingForbidden(f"blocked {method} to {u.hostname}: this bot only reads public market data")
    if u.hostname not in ALLOWED_POST_HOSTS:
        blob = url + " " + str(params or "") + " " + str(headers or "")
        if _RX.search(blob):
            raise TradingForbidden("blocked: trading/account/signed endpoint is not allowed")


_installed = False


def install_http_guard():
    """Patch requests so that no non-GET / signed / trading request can leave this process (Telegram POST excepted)."""
    global _installed
    if _installed:
        return
    import requests
    orig = requests.sessions.Session.request

    def guarded(self, method, url, *a, **kw):
        check_request(method, str(url), kw.get("params"), kw.get("headers"))
        return orig(self, method, url, *a, **kw)
    requests.sessions.Session.request = guarded
    _installed = True


def forbid_secret_leak(text):
    from .config import redact
    return redact(text)
