"""The interactive page docs/index.html fits the Markdown pages that it reads.

It takes everything from them while it runs, so a new page, a renamed heading or a table
with other columns could leave a hole in it. These tests read the files only. How the
page looks and behaves is not tested here.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

DOCS = Path(__file__).parents[1] / "docs"
SITE = DOCS / "site"
_FIGURE = re.compile(r"^<!-- figure: ([\w-]+) -->$", re.M)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _list_pages() -> set[str]:
    """List all pages but the start page and the one that only catches old links."""
    pages = {page.relative_to(DOCS).as_posix() for page in DOCS.rglob("*.md")}
    return pages - {"index.md", "UserGuide.md"}


def test_every_page_is_in_the_menu():
    # The menu is made from the links in index.md.
    linked = set(re.findall(r"\]\(([\w/-]+\.md)", _read(DOCS / "index.md")))

    assert linked == _list_pages()


def test_every_page_has_an_address_of_its_own():
    # The address holds the name of the file without its folder, as in #name-animals.
    names = [Path(page).stem for page in _list_pages()]

    assert len(names) == len(set(names))
    assert not any("--" in name for name in names)  # it separates page and heading


def test_every_figure_has_its_place_and_its_code():
    shown = {name for page in DOCS.rglob("*.md") for name in _FIGURE.findall(_read(page))}
    written = {file.stem for file in (SITE / "figures").glob("*.js")}

    assert shown == written


def test_the_page_finds_all_its_files():
    # GitHub Pages tells Films.js from films.js, macOS and Windows do not.
    there = {file.relative_to(DOCS).as_posix() for file in DOCS.rglob("*")}
    wanted = {
        name
        for name in re.findall(r'\b(?:src|href)="([^"#]+)"', _read(DOCS / "index.html"))
        if not name.startswith("https:")
    }
    for file in SITE.rglob("*.js"):
        folder = file.parent.relative_to(DOCS)
        for name in re.findall(r'from "(\.[^"]+)"', _read(file)):
            wanted.add(_join(folder, name))
        wanted.update(re.findall(r'"(site/data/[^"$]+)"', _read(file)))

    assert wanted <= there


def test_the_page_asks_no_other_server():
    page = _read(DOCS / "index.html")
    styles = "\n".join(_read(file) for file in SITE.glob("*.css"))
    texts = "\n".join(_read(file) for file in DOCS.rglob("*.md"))

    assert not re.search(r'<(?:link|script)[^>]*"https?:', page)
    assert not re.search(r"(?:url\(|@import)[^;]*https?:", styles)
    assert not re.search(r"!\[[^\]]*\]\(http|<img[^>]*http", texts)


def test_every_data_file_is_used():
    code = "\n".join(_read(file) for file in SITE.rglob("*.js"))
    code += "\n".join(_read(file) for file in SITE.rglob("*.css"))

    # A figure names a list of records without its ending, readData("pieces"), and the
    # parts of a large file by their number, `recording-points-${number}.bin`.
    unused = [
        file.name
        for file in (SITE / "data").iterdir()
        if file.name not in code
        and f'readData("{file.stem}")' not in code
        and re.sub(r"\d+", "${number}", file.name) not in code
    ]
    assert not unused


def test_the_figure_about_bouts_counts_like_its_table():
    page = _read(DOCS / "explanation" / "bout-detection.md")
    rows = re.search(r"\| Threshold \|(.+)\|\n.+\n\| Bouts \|(.+)\|", page).groups()
    thresholds, counts = ([int(cell) for cell in row.split("|")] for row in rows)

    hills = json.loads(_read(SITE / "data" / "recording.json"))["hills"]
    drawn = [sum(hill["highest"] >= limit for hill in hills) for limit in thresholds]

    assert drawn == counts


def _join(folder: Path, name: str) -> str:
    parts = list(folder.parts)
    for part in name.split("/"):
        if part == "..":
            parts.pop()
        elif part != ".":
            parts.append(part)
    return "/".join(parts)
