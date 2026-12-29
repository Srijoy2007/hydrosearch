import cv2
import numpy as np
import pytest
from samples import BOX, scene

from hydrosearch.live import watch
from hydrosearch.live.pipeline import Seeker


@pytest.fixture
def clip(tmp_path, monkeypatch):
    """A three-frame video file, in a folder where the program can save its results."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(watch, "RAW_FRAMES", 2)
    path = tmp_path / "clip.avi"
    writer = watch.open_writer(path, "MJPG", 20, scene())
    for _ in range(3):
        writer.write(scene())
    writer.release()
    return path


def frames_of(path):
    video, frames = cv2.VideoCapture(str(path)), []
    while (read := video.read())[0]:
        frames.append(read[1])
    return frames


def dive(clip, live, **options):
    return watch.run_dive(cv2.VideoCapture(str(clip)), Seeker(lambda photo: BOX), "test", live, 20,
                          **options)


def test_a_camera_dive_keeps_the_raw_video(clip):
    assert len(list(dive(clip, live=True))) == 3
    parts = sorted(clip.parent.glob("runs/test_raw*.avi"))
    assert len(parts) == 2   # two frames in the first file, one in the second
    raw, camera = [f for part in parts for f in frames_of(part)], frames_of(clip)
    assert len(raw) == 3
    # Saving as JPEG changes pixels slightly, but there is no cleaning, box or status bar.
    assert raw[0].shape == camera[0].shape
    assert np.abs(raw[0].astype(int) - camera[0]).mean() < 3


def test_a_video_file_is_not_copied(clip):
    list(dive(clip, live=False))
    assert not list(clip.parent.glob("runs/*_raw*"))
    assert len(frames_of(clip.parent / "runs/test_watch.mp4")) == 3


def test_skipping_frames_keeps_the_right_time(clip):
    assert [seconds for seconds, _, _ in dive(clip, live=False, every=2)] == [0, 0.1]


def test_stopping_early_still_finishes_the_files(clip):
    running = dive(clip, live=True)
    next(running)
    running.close()
    assert len(frames_of(clip.parent / "runs/test_watch.mp4")) == 1


def test_newest_frame_ends_when_the_camera_does(clip):
    camera = watch.NewestFrame(cv2.VideoCapture(str(clip)))
    for _ in range(5):
        ok, _ = camera.read()
    assert not ok
    camera.release()


def test_only_large_pictures_are_shrunk():
    assert watch.shrink(np.zeros((2160, 3840, 3), np.uint8)).shape == (720, 1280, 3)
    assert watch.shrink(scene()).shape == scene().shape
