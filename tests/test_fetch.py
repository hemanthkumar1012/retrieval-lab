import asyncio

import httpx
import pytest

from app import fetch
from app.parsing import ParseError


def run(url, handler=None, addresses=None, monkeypatch=None, max_bytes=1000):
    if addresses is not None:
        async def fake(host, port):
            return addresses[host]
        monkeypatch.setattr(fetch, "public_address", fake)
    transport = httpx.MockTransport(handler) if handler else None
    return asyncio.run(fetch.fetch_page(url, max_bytes, transport))


@pytest.mark.parametrize("url", [
    "http://127.0.0.1/", "http://127.1/", "http://localhost/", "http://169.254.169.254/latest/meta-data",
    "http://10.0.0.5/", "http://192.168.1.1/", "http://0.0.0.0/", "http://2130706433/",
    "file:///etc/passwd", "ftp://example.com/", "https://user:pw@example.com/", "https://example.com:8080/",
])
def test_private_and_odd_addresses_are_refused(url):
    with pytest.raises(ParseError):
        run(url)


def test_connects_to_the_checked_address_with_the_original_host(monkeypatch):
    def handler(request):
        assert request.url.host == "93.184.216.34"
        assert request.headers["host"] == "example.com"
        assert request.extensions["sni_hostname"] == "example.com"
        return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, content=b"<p>hi</p>")

    name, body = run("https://example.com/a", handler, {"example.com": "93.184.216.34"}, monkeypatch)
    assert (name, body) == ("example.com.html", b"<p>hi</p>")


def test_a_redirect_is_checked_again():
    # the first hop is a public address given literally, the second points inside
    def handler(request):
        return httpx.Response(302, headers={"location": "http://169.254.169.254/latest"})

    with pytest.raises(ParseError, match="public internet"):
        run("http://93.184.216.34/", handler)


def test_size_and_type_limits(monkeypatch):
    where = {"example.com": "93.184.216.34"}
    big = httpx.Response(200, headers={"content-type": "text/html"}, content=b"x" * 2000)
    with pytest.raises(ParseError, match="too large"):
        run("https://example.com/", lambda r: big, where, monkeypatch)
    image = httpx.Response(200, headers={"content-type": "image/png"}, content=b"x")
    with pytest.raises(ParseError, match="not a web page"):
        run("https://example.com/", lambda r: image, where, monkeypatch)
