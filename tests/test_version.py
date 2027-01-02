import re
from pathlib import Path

from hydrosearch import __version__

ROOT = Path(__file__).parents[1]


def test_every_file_has_the_same_version():
    newest = re.search(r"^## (\d+\.\d+\.\d+),", (ROOT / "CHANGELOG.md").read_text(), re.MULTILINE)
    assert newest[1] == __version__
    assert f"\nversion: {__version__}\n" in (ROOT / "CITATION.cff").read_text()
    readme = (ROOT / "README.md").read_text()
    assert f"version-{__version__}-blue" in readme
    assert f"This is version {__version__}." in readme


def test_readme_links_point_to_real_files():
    for link in re.findall(r"\]\(([^)#]+)\)", (ROOT / "README.md").read_text()):
        if not link.startswith("http"):
            assert (ROOT / link.replace("%20", " ")).exists(), link
