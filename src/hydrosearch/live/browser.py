"""The driver's screen, as a web page on this computer. No programming needed to use it.

    python -m hydrosearch.live.browser

The page opens by itself. Only this computer can reach it, and nothing is sent to the internet.
"""
import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2

from hydrosearch.live.pipeline import PERSON, Seeker
from hydrosearch.live.watch import dive_name, draw_boxes, open_video, run_dive
from hydrosearch.vision.detect import add_detector_options, make_detector

logger = logging.getLogger(__name__)

PAGE = Path(__file__).with_name("page.html")
VIDEO_TYPES = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".3gp"}
PORTS = range(8765, 8775)
FILE_FPS = 10             # frames looked at for each second of a video file
SPARE_SPACE = 2 * 10**9   # keep this many bytes free on the disk
NEW_FIND_AFTER = 10.0     # seconds without a box before the next one is a new sighting
MOST_FINDS = 200


def camera_source(text):
    """Turn what the user typed into a camera number or a phone's web address."""
    text = text.strip()
    if re.fullmatch(r"[0-9]", text):
        return text
    if "://" not in text:
        text = "http://" + text
    address = urlparse(text)
    if address.scheme not in ("http", "https", "rtsp") or not address.hostname:
        raise ValueError("That address doesn't look right. It should be like 192.168.1.5:8080")
    if address.scheme != "rtsp" and address.path in ("", "/"):
        text = text.rstrip("/") + "/video"   # where the usual phone apps put their picture
    return text


def to_jpeg(picture):
    return cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


class Session:
    """The one dive that can run at a time, and the latest things to show about it."""

    def __init__(self, detector):
        self.detector = detector
        self.lock = threading.Lock()
        self.thread = None
        self.stop_asked = False
        self._clear("ready", "")

    def _clear(self, phase, message):
        self.phase, self.message = phase, message   # ready, connecting, running, done or error
        self.pictures, self.finds = {}, []
        self.latest, self.changed = {}, time.monotonic()

    def start(self, source):
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                raise ValueError("It is already running. Press Stop first.")
            if shutil.disk_usage(".").free < SPARE_SPACE:
                raise ValueError("This computer's disk is nearly full. Free some space first.")
            self.stop_asked = False
            self._clear("connecting", "Opening the picture...")
            self.thread = threading.Thread(target=self._run, args=(source,), daemon=True)
            self.thread.start()

    def stop(self):
        self.stop_asked = True

    def _run(self, source):
        try:
            self._dive(source)
        except ValueError:
            self.phase = "error"
            self.message = "Could not open that camera or video. Check it and try again."
        except Exception:
            logger.exception("the dive stopped")
            self.phase = "error"
            self.message = "Something went wrong. Everything recorded so far is saved."

    def _dive(self, source):
        video, live, fps = open_video(source)
        frames = 0 if live else video.get(cv2.CAP_PROP_FRAME_COUNT)
        every = 1 if live else max(1, round(fps / FILE_FPS))
        dive = run_dive(video, Seeker(self.detector), dive_name(source), live, fps, every)
        count, last_person = 0, None
        with closing(dive):   # closing finishes the saved files
            for seconds, frame, result in dive:
                count += 1
                boxes = to_jpeg(draw_boxes(result))
                if result.status == PERSON:
                    # A sighting is a moment, not a person: we can't tell people apart.
                    score = max(d.score for d in result.detections)
                    is_new = last_person is None or seconds - last_person > NEW_FIND_AFTER
                    if is_new and len(self.finds) < MOST_FINDS:
                        self.finds.append((seconds, score, boxes))
                    elif not is_new and score > self.finds[-1][1]:
                        self.finds[-1] = (seconds, score, boxes)   # keep the surest picture
                    last_person = seconds
                self.pictures = {"boxes": boxes, "camera": to_jpeg(frame)}
                self.latest = {
                    "number": count, "seconds": seconds, "status": result.status,
                    "people": len(result.detections), "view": result.quality.level,
                    "reason": result.quality.reason,
                    "progress": min(1, count * every / frames) if frames > 0 else None}
                self.changed = time.monotonic()
                self.phase, self.message = "running", ""
                if self.stop_asked:
                    break
        if count == 0:
            raise ValueError("no pictures")
        if live and not self.stop_asked:
            self.phase = "error"
            self.message = "The camera stopped sending pictures. Everything so far is saved."
        else:
            self.phase, self.message = "done", "Finished. Everything is saved."

    def state(self):
        return {"phase": self.phase, "message": self.message, **self.latest,
                "age": time.monotonic() - self.changed,   # so the page never shows old as new
                "finds": [seconds for seconds, _, _ in self.finds]}


def save_upload(stream, length, name):
    """Copy a chosen video into runs/uploads and return its path."""
    kind = Path(name).suffix.lower()
    if kind not in VIDEO_TYPES:
        raise ValueError("That isn't a video this program knows. Use MP4 or MOV.")
    if shutil.disk_usage(".").free < length + SPARE_SPACE:
        raise ValueError("Not enough free disk space for that video.")
    folder = Path("runs") / "uploads"
    folder.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(name).stem)[:60]
    path = folder / f"{time.strftime('%Y%m%d_%H%M%S')}_{stem}{kind}"
    left = length
    with open(path, "wb") as file:
        while left > 0 and (part := stream.read(min(left, 1 << 20))):
            file.write(part)
            left -= len(part)
    if left:
        path.unlink()
        raise ValueError("The video didn't copy fully. Try again.")
    return str(path)


def open_folder():
    """Show the saved files in the computer's own file window."""
    folder = Path("runs").resolve()
    folder.mkdir(exist_ok=True)
    if sys.platform == "win32":
        os.startfile(folder)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(folder)])


class Handler(BaseHTTPRequestHandler):
    session = None   # set in make_server

    def log_message(self, *args):
        pass   # the page asks many times a second, which would flood the window

    def reply(self, body, kind="application/json", code=200):
        if kind == "application/json":
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def from_this_computer(self):
        """Other websites open in the same browser must not see or control the camera."""
        port = self.server.server_address[1]
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def do_GET(self):
        if not self.from_this_computer():
            return self.reply({"error": "not allowed"}, code=403)
        path = urlparse(self.path).path
        session = self.session
        if path == "/":
            return self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")
        if path == "/state":
            return self.reply(session.state())
        picture = None
        if path.startswith("/picture/"):
            picture = session.pictures.get(path.removeprefix("/picture/"))
        elif match := re.fullmatch(r"/find/(\d{1,4})", path):
            finds = session.finds
            if int(match[1]) < len(finds):
                picture = finds[int(match[1])][2]
        if picture is None:
            return self.reply({"error": "not found"}, code=404)
        return self.reply(picture, "image/jpeg")

    def do_POST(self):
        # A page from another website cannot add this header without our permission.
        if not self.from_this_computer() or self.headers.get("X-HydroSearch") != "1":
            self.close_connection = True
            return self.reply({"error": "not allowed"}, code=403)
        address = urlparse(self.path)
        length = int(self.headers.get("Content-Length") or 0)
        try:
            if address.path == "/camera":
                self.session.start(camera_source(self.rfile.read(min(length, 500)).decode()))
            elif address.path == "/video":
                name = parse_qs(address.query).get("name", [""])[0]
                self.session.start(save_upload(self.rfile, length, name))
            elif address.path == "/stop":
                self.session.stop()
            elif address.path == "/folder":
                open_folder()
            else:
                return self.reply({"error": "not found"}, code=404)
        except (ValueError, OSError) as error:
            logger.warning("%s: %s", address.path, error)
            self.close_connection = True   # part of a refused video may still be on its way
            message = str(error) if isinstance(error, ValueError) else "That didn't work."
            return self.reply({"error": message}, code=400)
        return self.reply({"ok": True})


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False   # on Windows, reuse would let two copies share one port


def make_server(session, ports=PORTS):
    handler = type("OurHandler", (Handler,), {"session": session})
    for port in ports:
        try:
            return Server(("127.0.0.1", port), handler)
        except OSError:
            continue
    raise SystemExit("HydroSearch is already open too many times. Restart the computer.")


def main():
    parser = argparse.ArgumentParser(description="Open the driver's screen in the web browser")
    parser.add_argument("--no-open", action="store_true", help="don't open the page")
    add_detector_options(parser)
    args = parser.parse_args()
    try:
        session = Session(make_detector(args))
    except (OSError, ValueError, cv2.error) as error:
        parser.error(str(error))
    server = make_server(session)
    address = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"\nHydroSearch is running. If no page opened, go to {address}")
    print("Keep this window open. Close it when you are finished.\n", flush=True)
    if not args.no_open:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        session.stop()
        if session.thread is not None:
            session.thread.join(timeout=5)   # let it finish the saved files


if __name__ == "__main__":
    main()
