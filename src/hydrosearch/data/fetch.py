
import hashlib
import http.client
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

DATA = Path(__file__).parents[3] / "data"
PART = 16 * 1024 * 1024
WORKERS = 8


@dataclass(frozen=True)
class Source:
    """Something we download. The checksum pins the exact version our results came from."""

    url: str
    path: str
    size: int
    checksum: str
    page: str
    licence: str
    unpack: bool = False


SOURCES = {
    "drowning": Source(
        url="https://ndownloader.figshare.com/files/56039351",
        path="raw/drowning.zip",
        size=1_600_698_646,
        checksum="md5:3b8233ebe08cee0658b0852d8af0ee41",
        page="https://doi.org/10.6084/m9.figshare.29497235.v2",
        licence="NONE STATED. Private experiments only until the authors reply.",
        unpack=True,
    ),
    "vddc_photos": Source(
        url="https://conservancy.umn.edu/server/api/core/bitstreams/"
            "34ef37fe-6145-4931-af1e-068be0380dfa/content",
        path="raw/vddc_images.zip",
        size=8_196_894_778,
        checksum="md5:1623b624d15770ba3e13ab447394a076",
        page="https://doi.org/10.13020/6qrp-wy09",
        licence="CC BY-SA 3.0 US. Credit de Langis, Fulton and Sattar.",
    ),
    "vddc_labels": Source(
        url="https://conservancy.umn.edu/server/api/core/bitstreams/"
            "7d68ed44-9d8a-4877-9fb9-0c37a3e80da5/content",
        path="raw/vddc_labels.zip",
        size=29_176_091,
        checksum="md5:01709b5fbf3911a5a4c545eb3822cfbd",
        page="https://doi.org/10.13020/6qrp-wy09",
        licence="CC BY-SA 3.0 US. Credit de Langis, Fulton and Sattar.",
    ),
    "yolox_nano": Source(
        url="https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/"
            "yolox_nano.onnx",
        path="models/yolox_nano.onnx",
        size=3_659_407,
        checksum="sha256:c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d",
        page="https://github.com/Megvii-BaseDetection/YOLOX",
        licence="Apache-2.0",
    ),
    "yolox_nano_weights": Source(
        url="https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/"
            "yolox_nano.pth",
        path="models/yolox_nano.pth",
        size=7694953,
        checksum="sha256:cd28f55fbbc1829f99d9ac9b38a16d259a22889739c8728ea877610201feff7b",
        page="https://github.com/Megvii-BaseDetection/YOLOX",
        licence="Apache-2.0",
    ),
}


def verify(path, checksum):
    
    kind, expected = checksum.split(":")
    with open(path, "rb") as f:
        return hashlib.file_digest(f, kind).hexdigest() == expected


def _part(url, folder, start, end, tries=6):
    
    path = folder / f"{start:012d}"
    want = end - start
    if path.exists() and path.stat().st_size == want:
        return path
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
            with urllib.request.urlopen(request, timeout=60) as answer:
                # NOTE: A server that ignores Range sends the whole file with code 200.
                if answer.status != 206 and start + want != int(answer.headers["Content-Length"]):
                    raise OSError("the server cannot send the file in parts")
                body = answer.read(want + 1)
            if len(body) != want:
                raise OSError(f"got {len(body)} of {want} bytes")
            path.write_bytes(body)
            return path
        except (OSError, http.client.HTTPException):
            if attempt == tries - 1:
                raise
            time.sleep(2**attempt)


def download(source, target):
    """Fetch in parallel parts, join them, and keep the result only if the checksum matches."""
    folder = target.with_name(target.name + ".parts")
    folder.mkdir(parents=True, exist_ok=True)
    starts = range(0, source.size, PART)
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(_part, source.url, folder, s, min(s + PART, source.size))
                for s in starts]
        paths = []
        for n, job in enumerate(jobs, 1):
            paths.append(job.result())
            print(f"\r{target.name}: {n}/{len(jobs)} parts", end="", flush=True)
    print()
    joined = target.with_name(target.name + ".joining")
    with open(joined, "wb") as out:
        out.writelines(path.read_bytes() for path in paths)
    if not verify(joined, source.checksum):
        joined.unlink()
        raise ValueError(f"{target.name}: checksum is wrong. The file changed or is damaged.")
    joined.replace(target)
    for path in paths:
        path.unlink()
    folder.rmdir()


def unpack(archive, folder):
    """Extract a zip, refusing any entry that would land outside the folder."""
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            path = PurePosixPath(name.replace("\\", "/"))
            if path.is_absolute() or ".." in path.parts or ":" in name:
                raise ValueError(f"unsafe path in {archive.name}: {name}")
        z.extractall(folder)


def get(name, data=DATA):
    """Return the local path of a source, downloading it only when needed."""
    source = SOURCES[name]
    target = data / source.path
    if not (target.exists() and target.stat().st_size == source.size
            and verify(target, source.checksum)):
        target.parent.mkdir(parents=True, exist_ok=True)
        download(source, target)
    if not source.unpack:
        return target
    folder = target.with_suffix("")
    # NOTE: The marker is written last, so a half-finished extraction is done again.
    done = folder / ".complete"
    if not done.exists():
        unpack(target, folder)
        done.write_text(source.checksum)
    return folder


def main():
    for name in sys.argv[1:] or SOURCES:
        source = SOURCES[name]
        print(f"{name}: {get(name)}\n  from {source.page}\n  licence: {source.licence}")


if __name__ == "__main__":
    main()
