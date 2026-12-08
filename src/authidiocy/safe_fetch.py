"""Fetch an image URL without letting the server be pointed at its own network (SSRF).

Every hop is resolved and every resolved address must be public: private, loopback,
link-local, reserved, multicast, unspecified and otherwise non-global addresses (IPv4 and
IPv6, including IPv4-mapped IPv6) are refused. Redirects are followed by hand (at most
`max_redirects`), re-checking the host of each hop.

Residual risk: the address is checked and then `requests` resolves the name again to connect,
so a DNS-rebinding attacker with a very short TTL could still win that race. Do not expose
this on an internal network; the app hides URL input under --share.
"""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urljoin, urlsplit

import requests


class UnsafeURL(ValueError):
    """The URL is malformed or points somewhere the server must not fetch from."""


def is_public_ip(addr: str) -> bool:
    ip = ipaddress.ip_address(addr.split("%")[0])  # drop an IPv6 zone id
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
                or ip.is_multicast or ip.is_unspecified or not ip.is_global)


def check_url(url: str, resolver=socket.getaddrinfo) -> None:
    """Raise UnsafeURL unless `url` is http(s) and every address its host resolves to is
    public."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise UnsafeURL("URL must start with http:// or https:// and name a host.")
    try:
        infos = resolver(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80),
                         type=socket.SOCK_STREAM)
    except OSError as e:
        raise UnsafeURL(f"Could not resolve {parts.hostname}: {e}") from e
    addrs = {i[4][0] for i in infos}
    if not addrs:
        raise UnsafeURL(f"{parts.hostname} did not resolve to any address.")
    bad = sorted(a for a in addrs if not is_public_ip(a))
    if bad:
        raise UnsafeURL(f"{parts.hostname} resolves to a non-public address ({bad[0]}); "
                        "refusing to fetch it.")


def fetch_bytes(url: str, max_bytes: int, max_redirects: int = 3, get=requests.get,
                resolver=socket.getaddrinfo, timeout: float = 10) -> bytes:
    """GET `url` (public hosts only, <= max_redirects hops) and return at most max_bytes."""
    for _ in range(max_redirects + 1):
        check_url(url, resolver)
        r = get(url, stream=True, timeout=timeout, allow_redirects=False,
                headers={"User-Agent": "authidiocy-demo"})
        if r.is_redirect or r.status_code in (301, 302, 303, 307, 308):
            loc = r.headers.get("Location")
            r.close()
            if not loc:
                raise UnsafeURL("Redirect without a Location header.")
            url = urljoin(url, loc)
            continue
        r.raise_for_status()
        buf = bytearray()
        for chunk in r.iter_content(64 * 1024):
            buf += chunk
            if len(buf) > max_bytes:
                r.close()
                raise UnsafeURL(f"Image is larger than {max_bytes // (1024 * 1024)} MB.")
        return bytes(buf)
    raise UnsafeURL(f"More than {max_redirects} redirects.")
