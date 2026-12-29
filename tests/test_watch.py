import sys

import cv2
import numpy as np
from samples import BOX, scene

from hydrosearch.live import watch


def frames_of(path):
    video, frames = cv2.VideoCapture(str(path)), []
    while (read := video.read())[0]:
        frames.append(read[1])
    return frames


def run_watch(monkeypatch, folder, source):
    """Run the real program on a short video. A camera number opens the same video."""
    clip = folder / "clip.avi"
    writer = watch.open_writer(clip, "MJPG", 20, scene())
    for _ in range(3):
        writer.write(scene())
    writer.release()
    open_video = cv2.VideoCapture
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: open_video(str(clip)))
    monkeypatch.setattr(watch, "make_detector", lambda args: lambda photo: BOX)
    monkeypatch.setattr(watch, "RAW_FRAMES", 2)
    monkeypatch.chdir(folder)
    monkeypatch.setattr(sys, "argv", ["watch", source or str(clip)])
    watch.main()
    monkeypatch.undo()
    return frames_of(clip)


def test_a_camera_dive_keeps_the_raw_video(monkeypatch, tmp_path):
    camera = run_watch(monkeypatch, tmp_path, "0")
    parts = sorted((tmp_path / "runs").glob("camera0_*_raw*.avi"))
    assert len(parts) == 2   # two frames in the first file, one in the second
    raw = [frame for part in parts for frame in frames_of(part)]
    assert len(raw) == len(camera) == 3
    # Saving as JPEG changes pixels slightly, but there is no cleaning, box or status bar.
    assert raw[0].shape == camera[0].shape
    assert np.abs(raw[0].astype(int) - camera[0]).mean() < 3


def test_a_video_file_is_not_copied(monkeypatch, tmp_path):
    run_watch(monkeypatch, tmp_path, "")
    assert not list((tmp_path / "runs").glob("*_raw*"))
    assert list((tmp_path / "runs").glob("*_watch.mp4"))
