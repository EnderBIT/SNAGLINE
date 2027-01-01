"""The sidecar must answer HEAD on its probe routes and 405 (not 501) for
other methods on routes that exist, draining the body first (issue #433)."""

from __future__ import annotations

import http.client
import threading

import pytest

from snagline import Monitor
from snagline.server.http_server import make_server


@pytest.fixture
def server():
    mon = Monitor.default()
    httpd = make_server(mon, host="127.0.0.1", port=0, auth_token=None)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield port
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def _request(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    # Mutating routes gate on a JSON content type (issue #388); the shipped
    # clients always send it, so mirror them here.
    if headers is None and method == "POST":
        headers = {"Content-Type": "application/json"}
    conn.request(method, path, body=body, headers=headers or {})
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp.status, resp.headers, data


# ------------------------------------------------------------ HEAD ----


@pytest.mark.parametrize("path", ["/health", "/metrics", "/risks", "/directive"])
def test_head_on_probe_routes_returns_200_not_501(server, path):
    status, headers, body = _request(server, "HEAD", path)
    assert status == 200, (status, body)
    # The whole point of HEAD: no body, same status.
    assert body == b""
    assert int(headers.get("Content-Length", 0)) >= 0


@pytest.mark.parametrize("path", ["/health", "/metrics", "/risks", "/directive"])
def test_head_advertises_the_same_length_as_get(server, path):
    get_status, get_headers, get_body = _request(server, "GET", path)
    head_status, head_headers, head_body = _request(server, "HEAD", path)
    assert get_status == head_status == 200
    assert head_body == b""
    # HEAD promises the same headers as GET, including the content length.
    assert head_headers.get("Content-Length") == get_headers.get("Content-Length")
    assert get_body != b""


def test_head_unknown_route_is_a_404(server):
    status, _, body = _request(server, "HEAD", "/nope")
    assert status == 404, (status, body)


# ------------------------------------------------- other methods ----


@pytest.mark.parametrize("method", ["PUT", "DELETE", "PATCH", "OPTIONS", "FOO"])
@pytest.mark.parametrize(
    ("path", "expected_allow"),
    [
        ("/health", "GET, HEAD"),
        ("/metrics", "GET, HEAD"),
        ("/directive", "GET, HEAD"),
        ("/events", "POST"),
        ("/hooks/claude-code", "POST"),
        ("/episodes/end", "POST"),
        ("/security/eval", "POST"),
        ("/risks", "GET, HEAD, POST"),
    ],
)
def test_other_method_on_a_known_route_is_405_not_501(
    server, method, path, expected_allow
):
    status, headers, body = _request(server, method, path)
    assert status == 405, (status, body)
    assert headers.get("Allow") == expected_allow


@pytest.mark.parametrize(
    ("method", "path", "expected_allow"),
    [
        ("GET", "/events", "POST"),
        ("GET", "/hooks/claude-code", "POST"),
        ("GET", "/episodes/end", "POST"),
        ("GET", "/security/eval", "POST"),
        ("POST", "/health", "GET, HEAD"),
        ("POST", "/metrics", "GET, HEAD"),
        ("POST", "/directive", "GET, HEAD"),
    ],
)
def test_wrong_get_or_post_method_is_405_with_route_allow_header(
    server, method, path, expected_allow
):
    body = b"{}" if method == "POST" else None
    status, headers, resp_body = _request(server, method, path, body=body)
    assert status == 405, (status, resp_body)
    assert headers.get("Allow") == expected_allow


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/events"),
        ("GET", "/security/eval"),
        ("POST", "/directive"),
    ],
)
def test_wrong_method_drains_its_body_before_answering(server, method, path):
    body = b"x" * (1024 * 1024)
    status, _, resp_body = _request(server, method, path, body=body)
    assert status == 405, (status, resp_body)


def test_drain_body_consumes_a_chunked_stream():
    """The wrong-method drain must consume a chunked body too, not just a
    declared Content-Length, or the reply is lost to RST (issue #434/#1342)."""
    import io
    from typing import Any

    from snagline.server.http_server import make_handler

    Handler = make_handler(Monitor.default(sinks=[]), auth_token=None)
    h: Any = object.__new__(Handler)
    h.headers = {"Transfer-Encoding": "chunked"}
    h.rfile = io.BytesIO(b"a\r\n0123456789\r\n0\r\n\r\n")
    assert h._drain_body() is True
    assert h.rfile.read() == b""


def test_head_on_post_only_route_is_405(server):
    status, _, body = _request(server, "HEAD", "/events")
    assert status == 405, (status, body)


def test_auth_is_checked_before_wrong_method_405():
    httpd = make_server(
        Monitor.default(), host="127.0.0.1", port=0, auth_token="secret"
    )
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        # /health GET and HEAD stay open.
        assert _request(port, "GET", "/health")[0] == 200
        assert _request(port, "HEAD", "/health")[0] == 200
        # Every other route checks the token before answering 404 or 405.
        for method, path in [
            ("GET", "/events"),
            ("GET", "/security/eval"),
            ("POST", "/directive"),
            ("PUT", "/security/eval"),
            ("POST", "/health"),
        ]:
            assert _request(port, method, path)[0] == 401, (method, path)
            status, headers, _ = _request(
                port,
                method,
                path,
                headers={"Authorization": "Bearer secret"},
            )
            assert status == 405, (method, path, status)
            assert headers.get("Allow") is not None
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def test_other_method_on_an_unknown_route_is_still_404(server):
    status, _, body = _request(server, "PUT", "/nope")
    assert status == 404, (status, body)


def test_other_method_drains_its_body_before_answering(server):
    """A body-carrying method on a known route must not be RST'd before the
    status line is read."""
    body = b"x" * (1024 * 1024)  # 1 MiB: an unread body reliably trips a reset
    status, _, resp_body = _request(server, "PUT", "/events", body=body)
    assert status == 405, (status, resp_body)


def test_get_and_post_are_unchanged(server):
    assert _request(server, "GET", "/health")[0] == 200
    assert _request(server, "GET", "/nope")[0] == 404
    # POST to an unknown route stays 404, not 405.
    assert _request(server, "POST", "/nope")[0] == 404
