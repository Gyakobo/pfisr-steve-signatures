import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import data_acquisition as da

BODY = b"x" * 5000


class Flaky(BaseHTTPRequestHandler):
    plan = []  # status codes to return, in order; then 200

    def do_GET(self):
        code = Flaky.plan.pop(0) if Flaky.plan else 200
        self.send_response(code)
        body = globals()["BODY"]
        self.send_header("Content-Length", str(len(body) if code == 200 else 0))
        self.end_headers()
        if code == 200:
            self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def server(monkeypatch):
    srv = HTTPServer(("127.0.0.1", 0), Flaky)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(da, "AMISR_URL", f"http://127.0.0.1:{srv.server_port}/{{exp}}/{{name}}")
    monkeypatch.setattr(da, "RETRY_BASE_S", 0)
    yield
    srv.shutdown()


def test_retries_5xx_then_succeeds(server, tmp_path):
    Flaky.plan = [502, 504]
    row = da.fetch_amisr("20140102.001_lp_1min-cal.h5", tmp_path, retries=5)
    assert row["status"] == "ok" and row["detail"] == "attempt 3" and row["bytes"] == len(BODY)
    assert not list(tmp_path.glob("*.part"))


def test_gives_up_after_retries(server, tmp_path):
    Flaky.plan = [502] * 10
    row = da.fetch_amisr("20140102.001_lp_1min-cal.h5", tmp_path, retries=2)
    assert row["status"] == "failed" and row["detail"] == "HTTP 502 after 3 attempts"


def test_404_not_retried(server, tmp_path):
    Flaky.plan = [404, 404, 404]
    row = da.fetch_amisr("20140102.001_lp_1min-cal.h5", tmp_path, retries=5)
    assert row["detail"] == "HTTP 404 after 1 attempts" and len(Flaky.plan) == 2
