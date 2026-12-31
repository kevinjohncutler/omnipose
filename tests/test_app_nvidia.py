"""The optional NVIDIA download of the Windows app (packaging/nvidia.py): which build a card gets, and the download."""
import hashlib
import importlib.util
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("app_nvidia", Path(__file__).parents[1] / "packaging" / "nvidia.py")
nvidia = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nvidia)


@pytest.mark.parametrize("capability, driver, tag", [
    ((6, 1), "582.78", "cu126"),    # GTX 10 series
    ((8, 6), "591.44", "cu130"),    # RTX 30 series
    ((8, 6), "566.36", "cu126"),    # the same card with a driver that is too old for CUDA 13
    ((12, 0), "591.44", "cu130"),   # RTX 50 series
    ((12, 0), "572.16", None),      # CUDA 12.6 does not know this card
    ((3, 5), "474.0", None),
])
def test_choose(capability, driver, tag):
    assert nvidia.choose([("card", capability, driver)]) == tag


def test_no_card():
    assert nvidia.choose([]) is None


DATA = bytes(range(256)) * 20000


class Server(BaseHTTPRequestHandler):
    cut = 0          # how many replies end early
    asked = []

    def do_GET(self):
        start = int(re.match(r"bytes=(\d+)-", self.headers["Range"]).group(1))
        self.asked.append(start)
        if start >= len(DATA):
            self.send_error(416)
            return
        self.send_response(206)
        self.send_header("Content-Length", str(len(DATA) - start))
        self.end_headers()
        end = len(DATA)
        if Server.cut:
            Server.cut -= 1
            end = start + (end - start) // 2
        self.wfile.write(DATA[start:end])

    def log_message(self, *a):
        pass


@pytest.fixture
def url(monkeypatch):
    monkeypatch.setattr(nvidia.time, "sleep", lambda s: None)
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    Server.cut, Server.asked = 0, []
    server = HTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/file"
    server.shutdown()
    server.server_close()


def test_download_goes_on_after_a_lost_connection(url, tmp_path):
    Server.cut = 2
    nvidia._download(url, hashlib.sha256(DATA).hexdigest(), tmp_path / "a.whl", lambda n: None)
    assert (tmp_path / "a.whl").read_bytes() == DATA
    assert Server.asked[0] == 0 and Server.asked == sorted(set(Server.asked)) and len(Server.asked) == 3


def test_download_cancel_then_resume(url, tmp_path):
    def stop(n):
        if n > len(DATA) // 3:
            raise nvidia.Cancelled
    with pytest.raises(nvidia.Cancelled):
        nvidia._download(url, hashlib.sha256(DATA).hexdigest(), tmp_path / "a.whl", stop)
    nvidia._download(url, hashlib.sha256(DATA).hexdigest(), tmp_path / "a.whl", lambda n: None)
    assert (tmp_path / "a.whl").read_bytes() == DATA and Server.asked[-1] > 0


def test_download_damaged_start_is_replaced(url, tmp_path):
    (tmp_path / "a.part").write_bytes(b"x" * 1000)
    nvidia._download(url, hashlib.sha256(DATA).hexdigest(), tmp_path / "a.whl", lambda n: None)
    assert (tmp_path / "a.whl").read_bytes() == DATA


def test_download_wrong_content_is_refused(url, tmp_path):
    with pytest.raises(OSError, match="damaged"):
        nvidia._download(url, "0" * 64, tmp_path / "a.whl", lambda n: None)
    assert not (tmp_path / "a.whl").exists()


@pytest.mark.parametrize("state, asked", [("absent", True), ("works", False), ("failed", True), ("declined", False), ("no card", False)])
def test_offer(state, asked, monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(nvidia, "cards", lambda: [] if state == "no card" else [("card", (6, 1), "582.78")])
    if state in ("works", "failed"):
        nvidia.folder("cu126").mkdir(parents=True)
        (nvidia.folder("cu126") / "tested.json").write_text('{"cards": [], "ok": %s}' % ("true" if state == "works" else "false"))
    if state == "declined":
        nvidia.root().mkdir(parents=True)
        (nvidia.root() / "declined").touch()
    shown = []
    monkeypatch.setattr(nvidia, "_task_dialog", lambda *a, **k: (shown.append(a), (2, True))[1])
    nvidia.offer()
    assert bool(shown) == asked
    if asked:     # "Don't ask again" was checked
        nvidia.offer()
        assert len(shown) == 1
