"""Downloads a public web page so it can be added as a document.

The address comes from a visitor, so the server must not be talked into opening something only it
can reach (localhost, a cloud metadata address, a private network). Every hop is resolved here, all
of its addresses must be public, and the connection goes to the address that was checked. Letting
the HTTP client resolve the name again would leave a gap for DNS to answer differently.
"""

import asyncio
import ipaddress
import socket

import httpx

from .parsing import ParseError

MAX_REDIRECTS = 4
USER_AGENT = "retrieval-lab/1.0 (https://github.com/hemanthkumar1012/retrieval-lab)"


async def public_address(host: str, port: int) -> str:
    # IPv4 only: serverless hosts often have no IPv6 route, and IPv6 has several ways to wrap a
    # private IPv4 address that would each need their own check
    try:
        found = await asyncio.get_running_loop().getaddrinfo(
            host, port, family=socket.AF_INET, type=socket.SOCK_STREAM
        )
    except (socket.gaierror, UnicodeError) as e:
        raise ParseError(f"Could not find the site {host}.") from e
    addresses = [ipaddress.ip_address(info[4][0]) for info in found]
    if not addresses or not all(a.is_global and not a.is_multicast for a in addresses):
        raise ParseError("That address is not on the public internet.")
    return str(addresses[0])


async def fetch_page(
    url: str, max_bytes: int, transport: httpx.AsyncBaseTransport | None = None
) -> tuple[str, bytes]:
    """Returns (filename, body) for a page or PDF. Raises ParseError with a message for the visitor."""
    timeout = httpx.Timeout(12, connect=5)
    async with httpx.AsyncClient(timeout=timeout, transport=transport, trust_env=False) as client:
        for _ in range(MAX_REDIRECTS + 1):
            try:
                target = httpx.URL(url)
            except httpx.InvalidURL as e:
                raise ParseError("That is not a valid web address.") from e
            if target.scheme not in ("http", "https") or not target.host or target.userinfo:
                raise ParseError("Use a full web address starting with https://")
            port = target.port or (443 if target.scheme == "https" else 80)
            if port not in (80, 443):
                raise ParseError("Only normal web addresses (ports 80 and 443) are supported.")
            address = await public_address(target.host, port)
            try:
                async with client.stream(
                    "GET",
                    target.copy_with(host=address),
                    headers={"Host": target.netloc.decode(), "User-Agent": USER_AGENT},
                    extensions={"sni_hostname": target.host},
                ) as resp:
                    if resp.is_redirect:
                        url = str(target.join(resp.headers["location"]))
                        continue
                    if resp.status_code >= 400:
                        raise ParseError(f"The site answered with an error ({resp.status_code}).")
                    kind = resp.headers.get("content-type", "").split(";")[0].strip().lower()
                    ext = {"text/html": ".html", "application/xhtml+xml": ".html", "application/pdf": ".pdf",
                           "text/plain": ".txt", "text/markdown": ".md"}.get(kind)
                    if ext is None:
                        raise ParseError("That address is not a web page, PDF or text file.")
                    body = bytearray()
                    async for part in resp.aiter_bytes():
                        body += part
                        if len(body) > max_bytes:
                            raise ParseError("That page is too large.")
                    return f"{target.host}{ext}", bytes(body)
            except httpx.HTTPError as e:
                raise ParseError("The site could not be reached.") from e
    raise ParseError("That address redirects too many times.")
