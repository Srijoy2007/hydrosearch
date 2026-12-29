import json
import threading
import time
import urllib.error
import urllib.request

import pytest
from samples import BOX, scene

from hydrosearch.live.browser import Session, camera_source, make_server
from hydrosearch.live.watch import open_writer


@pytest.fixture
def ask(tmp_path, monkeypatch):
    """A running server, and a function to talk to it."""
    monkeypatch.chdir(tmp_path)
    server = make_server(Session(lambda photo: BOX), ports=[0])
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://127.0.0.1:{server.server_address[1]}"

    def ask(path, body=None, headers=None):
        headers = {"X-HydroSearch": "1"} if headers is None else headers
        request = urllib.request.Request(address + path, body, headers)
        try:
            with urllib.request.urlopen(request, timeout=10) as answer:
                return answer.status, answer.read()
        except urllib.error.HTTPError as error:
            return error.code, error.read()

    yield ask
    server.shutdown()
    server.server_close()


def video_bytes(folder):
    path = folder / "made.avi"
    writer = open_writer(path, "MJPG", 10, scene())
    for _ in range(5):
        writer.write(scene())
    writer.release()
    return path.read_bytes()


def test_a_chosen_video_is_searched_and_saved(ask, tmp_path):
    assert ask("/video?name=My%20dive.avi", video_bytes(tmp_path))[0] == 200
    for _ in range(100):
        state = json.loads(ask("/state")[1])
        if state["phase"] not in ("connecting", "running"):
            break
        time.sleep(0.1)
    assert (state["phase"], state["status"], state["number"]) == ("done", "PERSON", 5)
    assert state["finds"] == [0]   # one person in view all along is one find
    for picture in ("/picture/boxes", "/picture/camera", "/find/0"):
        assert ask(picture)[1].startswith(b"\xff\xd8")   # how every JPEG begins
    assert len(list(tmp_path.glob("runs/*_My_dive_watch.mp4"))) == 1


def test_wrong_files_and_missing_pictures_are_refused(ask):
    code, reply = ask("/video?name=notes.txt", b"hello")
    assert code == 400 and "MP4" in json.loads(reply)["error"]
    assert ask("/find/7")[0] == ask("/picture/../../secret")[0] == 404


def test_other_websites_cannot_use_the_camera(ask):
    assert ask("/camera", b"0", headers={})[0] == 403
    assert ask("/state", headers={"Host": "evil.example"})[0] == 403


def test_camera_source():
    assert camera_source(" 1 ") == "1"
    assert camera_source("192.168.1.5:8080") == "http://192.168.1.5:8080/video"
    assert camera_source("http://10.0.0.2:4747/video") == "http://10.0.0.2:4747/video"
    for bad in ("file:///etc/passwd", "", "http://"):
        with pytest.raises(ValueError):
            camera_source(bad)


def test_a_flickering_box_is_one_sighting_with_the_surest_picture(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    video_bytes(tmp_path)
    scores = iter([0.5, 0, 0.9, 0, 0.6])   # one for each of the five frames

    def detector(photo):
        box = BOX.copy()
        box[0, 4] = score = next(scores)
        return box if score else box[:0]
    monkeypatch.setattr("hydrosearch.live.pipeline.Cleaner.__call__", lambda self, photo: 1 / 0)
    session = Session(detector)
    session._dive(str(tmp_path / "made.avi"))
    assert [(seconds, round(score, 1)) for seconds, score, _ in session.finds] == [(0.2, 0.9)]
