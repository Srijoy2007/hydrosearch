"""Downloads are tested against a small local server, so no internet is needed."""

import hashlib
import http.server
import threading
import zipfile

import pytest

from hydrosearch.data import fetch

BODY = bytes(range(256)) * 400


@pytest.fixture
def server(monkeypatch):
    """Serves BODY in ranges. The first request for each range fails."""
    monkeypatch.setattr(fetch, "PART", 30_000)
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        close_connection = True

        def log_message(self, *args):
            pass

        def do_GET(self):
            wanted = self.headers["Range"]
            seen.append(wanted)
            if seen.count(wanted) == 1:
                # NOTE: Fail in two ways: an error page, or a connection that dies half way.
                if len(seen) % 2:
                    self.send_error(503)
                else:
                    self.send_response(206)
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    self.wfile.write(b"ffff\r\nshort")
                return
            a, b = map(int, wanted.removeprefix("bytes=").split("-"))
            self.send_response(206)
            self.send_header("Content-Length", str(b - a + 1))
            self.end_headers()
            self.wfile.write(BODY[a:b + 1])

    web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{web.server_port}/file", seen
    web.shutdown()


def source(url, checksum=None):
    good = "sha256:" + hashlib.sha256(BODY).hexdigest()
    return fetch.Source(url, "raw/file.bin", len(BODY), checksum or good, "", "")


def test_retries_joins_and_downloads_only_once(server, tmp_path, monkeypatch):
    url, seen = server
    monkeypatch.setitem(fetch.SOURCES, "x", source(url))
    path = fetch.get("x", tmp_path)
    assert path.read_bytes() == BODY
    count = len(seen)
    assert count == 8
    fetch.get("x", tmp_path)
    assert len(seen) == count
    assert [p.name for p in path.parent.iterdir()] == ["file.bin"]


def test_wrong_checksum_is_never_kept(server, tmp_path):
    target = tmp_path / "file.bin"
    with pytest.raises(ValueError, match="checksum"):
        fetch.download(source(server[0], "sha256:" + "0" * 64), target)
    assert not target.exists()


def test_damaged_file_is_downloaded_again(server, tmp_path, monkeypatch):
    monkeypatch.setitem(fetch.SOURCES, "x", source(server[0]))
    path = fetch.get("x", tmp_path)
    path.write_bytes(BODY[:-1] + b"!")
    assert fetch.get("x", tmp_path).read_bytes() == BODY


@pytest.mark.parametrize("name", ["../evil.txt", "/evil.txt", "a/../../evil.txt", "..\\evil.txt"])
def test_zip_cannot_write_outside_its_folder(name, tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(name, "x")
    with pytest.raises(ValueError, match="unsafe"):
        fetch.unpack(archive, tmp_path / "out")
    assert not (tmp_path / "out").exists()
