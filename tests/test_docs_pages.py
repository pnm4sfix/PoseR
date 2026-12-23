"""The pages of the docs fit the code, their links work, and pictures are explained.

Every check of the pages reports all problems at once. The recipes on the pages are
tested in tests/e2e/test_docs.py.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from urllib.parse import unquote

import pytest
import yaml

from poser.core.schemas.training import TrainingConfig

ROOT = Path(__file__).parents[1]
_CODE = re.compile(
    r"^ *(```|~~~).*?^ *\1 *$|<!--.*?-->|(?<!`)`[^`\n]+`(?!`)", re.M | re.S
)
_FENCE = re.compile(r"^ *(```|~~~).*?^ *\1 *$|<!--.*?-->", re.M | re.S)
_LINK = re.compile(
    r"\]\(\s*<?((?:[^()\s<>]|\([^()\s]*\))+)"  # [text](target), ![text](target)
    r"|^\[[^\]\n]+\]:\s*<?([^\s>]+)"  # [name]: target
    r"|\b(?:src|href)=[\"']([^\"']+)",  # <img src="target">, <a href="target">
    re.M,
)
_PICTURE = re.compile(
    r"!\[(?P<text>[^\]]*)\]\(\s*<?(?P<file>[^\s)>]+)[^)]*\)|(?P<html><img\b[^>]*>)"
)
_CAPTION = re.compile(r"[ \t]*\*[^*\n]*\bPoseR v?\d+\.\d+[^*\n]*\*[ \t]*(?:\n|$)")


def find_pages(root: Path) -> list[Path]:
    return [root / "README.md", *sorted((root / "docs").rglob("*.md"))]


def find_links(page: Path) -> list[tuple[int, str]]:
    """Return line and target of every link or picture that is no web address."""
    text = _blank(_CODE, page.read_text(encoding="utf-8"))
    found = [
        (_line(text, m.start()), m[1] or m[2] or m[3]) for m in _LINK.finditer(text)
    ]
    return [(line, to) for line, to in found if not re.match(r"[a-z][a-z+.-]*:|//", to)]


def find_anchors(page: Path) -> set[str]:
    """Return what can follow # in a link to the page, by the rules of GitHub."""
    text = _blank(_FENCE, page.read_text(encoding="utf-8"))
    anchors = set(re.findall(r"<\w+[^>]*\b(?:id|name)=[\"']([^\"']+)", text))
    seen: Counter[str] = Counter()
    for heading in re.findall(
        r"^ {0,3}#{1,6}[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$", text, re.M
    ):
        shown = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", heading)
        shown = re.sub(r"<[^>]+>", "", shown)
        anchor = re.sub(r"[^\w\- ]", "", shown.lower()).replace(" ", "-")
        anchors.add(f"{anchor}-{seen[anchor]}" if seen[anchor] else anchor)
        seen[anchor] += 1
    return anchors


def check_links(root: Path) -> list[str]:
    problems = []
    for page in find_pages(root):
        for line, link in find_links(page):
            target, _, anchor = unquote(link).partition("#")
            file = _resolve(root, page, target) if target else page
            at = f"{page.relative_to(root).as_posix()}:{line}"
            if not _exists(file):
                problems.append(f"{at}: there is no file {link}")
            elif anchor and file.suffix == ".md" and anchor not in find_anchors(file):
                problems.append(f"{at}: there is no heading {link}")
    return problems


def check_pictures(root: Path) -> list[str]:
    """Check alternative texts and captions, but not of the logo and web pictures."""
    problems = []
    for page in find_pages(root):
        text = _blank(_CODE, page.read_text(encoding="utf-8"))
        tables = [m.span() for m in re.finditer(r"<table\b.*?</table>", text, re.S)]
        for picture in _PICTURE.finditer(text):
            html = picture["html"] or ""
            file = picture["file"] or _read_attribute(html, "src")
            if re.match(r"https?:", file) or file.endswith("/logo.png"):
                continue
            at = f"{page.relative_to(root).as_posix()}:{_line(text, picture.start())}"
            alternative = picture["text"] or _read_attribute(html, "alt")
            if alternative.strip().lower() in ("", "alt text", "image"):
                problems.append(f"{at}: {file} has no alternative text")
            in_table = any(a < picture.start() < b for a, b in tables)
            below = text[picture.end() :].partition("\n")[2]
            if not in_table and not _CAPTION.match(below):
                problems.append(f"{at}: {file} has no caption that names a version")
    return problems


def check_assets(root: Path) -> list[str]:
    assets = root / "docs" / "assets"
    used = {
        _resolve(root, page, unquote(link).partition("#")[0])
        for page in find_pages(root)
        for _, link in find_links(page)
    }
    return [
        f"no page shows {file.relative_to(root).as_posix()}"
        for file in sorted(assets.rglob("*"))
        if file.is_file()
        and not file.name.startswith(".")
        and assets / "first-version" not in file.parents
        and file not in used
    ]


def _blank(pattern: re.Pattern[str], text: str) -> str:
    """Empty what pattern finds, but keep its line ends, so that lines keep numbers."""
    return pattern.sub(lambda found: "\n" * found[0].count("\n"), text)


def _line(text: str, position: int) -> int:
    return text.count("\n", 0, position) + 1


def _read_attribute(html: str, name: str) -> str:
    found = re.search(rf"\b{name}=([\"'])(.*?)\1", html, re.S)
    return found[2] if found else ""


def _resolve(root: Path, page: Path, target: str) -> Path:
    """Return the file of a link. Path.resolve would correct its letters on Windows."""
    folder = root if target.startswith("/") else page.parent
    return Path(os.path.normpath(folder / target.lstrip("/")))


def _exists(path: Path) -> bool:
    """Compare letter by letter: GitHub tells Logo.png from logo.png, macOS does not."""
    return path.exists() and all(
        part.name in {entry.name for entry in part.parent.iterdir()}
        for part in (path, path.parent)
    )


@pytest.fixture
def docs(tmp_path) -> Path:
    """An empty README.md and an empty docs folder."""
    (tmp_path / "docs" / "assets").mkdir(parents=True)
    (tmp_path / "README.md").touch()
    return tmp_path


@pytest.fixture(scope="module")
def make_reference():
    """The script docs/make_reference.py."""
    spec = spec_from_file_location("make_reference", ROOT / "docs/make_reference.py")
    script = module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def test_the_page_of_settings_fits_the_code(make_reference):
    page = (ROOT / "docs/reference/configuration.md").read_text(encoding="utf-8")

    now = make_reference.write_configuration_page()
    assert page == now, "Run: python docs/make_reference.py"


def test_the_page_of_commands_fits_the_code(make_reference):
    page = (ROOT / "docs/reference/cli.md").read_text(encoding="utf-8")
    # Other versions of typer put the same commands and options into other sentences.
    names = re.compile(r"^#+ poser.*$|--[\w-]+", re.M)

    now = make_reference.write_cli_page()
    assert names.findall(page) == names.findall(now), (
        "Run: python docs/make_reference.py"
    )


def test_the_example_config_shows_every_setting():
    page = (ROOT / "docs/reference/configuration.md").read_text(encoding="utf-8")
    [example] = re.findall(r"^```yaml\n(.*?)^```$", page, re.M | re.S)
    shown = yaml.safe_load(example)
    settings = TrainingConfig.model_validate(shown).model_dump()

    assert shown.keys() == settings.keys()
    for name, section in settings.items():
        if isinstance(section, dict):
            assert shown[name].keys() == section.keys()


@pytest.mark.parametrize(
    "check",
    [
        pytest.param(check_links, id="broken links"),
        pytest.param(check_pictures, id="unexplained pictures"),
        pytest.param(check_assets, id="unused pictures"),
    ],
)
def test_the_pages_have_no(check):
    problems = check(ROOT)

    assert not problems, f"{len(problems)} problems:\n" + "\n".join(problems)


def test_broken_links_are_found(docs):
    (docs / "README.md").write_text(
        "[good](docs/a.md#one--two) ![gone](docs/assets/gone.png)\n"
        "[web](https://example.org/x.md) [mail](mailto:a@example.org)\n"
        "`[code](no.md)`\n"
        "```\n[code](no.md)\n```\n"
        '<a href="docs/a.md#three">wrong heading</a> [case](docs/A.md)\n'
    )
    (docs / "docs" / "a.md").write_text(
        "# One & two\n## `poser train`\n## Same\n## Same\n```\n# no heading\n```\n"
        "[up](../README.md) [1](#poser-train) [2](#same-1) [3](#no-heading)\n"
        "[4](#same-2)"
    )

    assert check_links(docs) == [
        "README.md:1: there is no file docs/assets/gone.png",
        "README.md:7: there is no heading docs/a.md#three",
        "README.md:7: there is no file docs/A.md",
        "docs/a.md:8: there is no heading #no-heading",
        "docs/a.md:9: there is no heading #same-2",
    ]


@pytest.mark.parametrize(
    ("heading", "anchor"),
    [
        ("1. Installation & Setup", "1-installation--setup"),
        ("W1 — I already have it; I want", "w1--i-already-have-it-i-want"),
        ("behaviour_schema", "behaviour_schema"),
        ("The [guide](a.md) for **you**?", "the-guide-for-you"),
        ("▶ Start", "-start"),
    ],
)
def test_anchors_follow_the_rules_of_github(docs, heading, anchor):
    page = docs / "docs" / "a.md"
    page.write_text(f"## {heading}\n", encoding="utf-8")

    assert find_anchors(page) == {anchor}


def test_pictures_without_an_explanation_are_found(docs):
    (docs / "README.md").write_text(
        "[![](https://example.org/badge.svg)](https://example.org)\n"
        "![A panel](a.png)\n*The panel. PoseR 0.0.1b8.dev*\n\n"
        "![](b.png)\n*The panel. PoseR 0.0.1b8.dev*\n\n"
        "![A panel](c.png)\n*The panel.*\n\n"
        "![A panel](d.png)\n\n*The panel. PoseR 0.0.1b8.dev*\n\n"
        '<table><tr><td>\n<img src="e.png" alt="Small">\n</td></tr></table>\n'
        '<img src="f.png">\n'
    )

    assert check_pictures(docs) == [
        "README.md:5: b.png has no alternative text",
        "README.md:8: c.png has no caption that names a version",
        "README.md:11: d.png has no caption that names a version",
        "README.md:18: f.png has no alternative text",
        "README.md:18: f.png has no caption that names a version",
    ]


def test_pictures_that_no_page_shows_are_found(docs):
    assets = docs / "docs" / "assets"
    (assets / "ui").mkdir()
    (assets / "first-version").mkdir()
    for name in ("shown.png", "ui/table.png", "ui/lost.png", "first-version/old.png"):
        (assets / name).touch()
    (docs / "README.md").write_text(
        '![Shown](docs/assets/shown.png)\n<img src="docs/assets/ui/table.png">\n'
    )

    assert check_assets(docs) == ["no page shows docs/assets/ui/lost.png"]
