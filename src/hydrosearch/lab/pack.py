"""Make one ZIP that a friend can use without knowing any programming.

    python -m hydrosearch.lab.pack

Only the files listed here go in. Everything else stays out, so the private photos can't slip in.
"""
import zipfile
from pathlib import Path

from hydrosearch.vision.detect import MODEL

FOLDER = "HydroSearch"
ZIP = Path("runs/HydroSearch.zip")


def files_to_pack():
    """Return {name inside the ZIP: file on this computer}."""
    files = {name: Path(name) for name in ("pyproject.toml", "uv.lock", MODEL)}
    for path in Path("src/hydrosearch").rglob("*"):
        if path.suffix in (".py", ".html"):
            files[path.as_posix()] = path
    for path in Path("share").iterdir():   # the guide and start buttons go at the top
        files[path.name] = path
    return files


def main():
    files = files_to_pack()
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise SystemExit(f"missing: {', '.join(missing)}. Run this from the project folder.")
    ZIP.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name, path in sorted(files.items()):
            bundle.write(path, f"{FOLDER}/{name}")   # also keeps "may be run" marks for Mac
    print(f"saved {ZIP}: {len(files)} files, {ZIP.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
