"""Write the reference pages for the commands and the configuration from the code.

Run it after a change to a command or to a setting:

    python docs/make_reference.py

The sentences around the generated parts are in docs/templates.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from string import Template
from typing import Any

import typer
from pydantic import BaseModel
from typer.cli import get_docs_for_click
from typer.core import MARKUP_MODE_KEY

from poser.cli.main import app
from poser.core.schemas.training import TrainingConfig

DOCS = Path(__file__).parent
# The descriptions of these settings in the code are wrong or incomplete, so the table
# takes the comment of the example in the template, as for settings without a description.
EXPLAINED_IN_EXAMPLE = {
    *("T", "T2", "C", "M", "denominator", "center_node", "head_node", "transforms"),
    *("ideal_sample_no", "T_method", "output_dir", "run_name", "species", "auto_lr"),
    *("layout", "weighted_random_sampler", "class_weights", "architecture"),
}


def write_cli_page() -> str:
    """Return the page with every command and its options."""
    group = typer.main.get_command(app)
    _use_whole_summaries(group)
    context = typer.Context(group, info_name="poser", obj={MARKUP_MODE_KEY: "rich"})
    commands = get_docs_for_click(obj=group, ctx=context, name="poser")

    commands = re.sub(r"^(#+) `(.+)`$", r"\1 \2", commands, flags=re.M)
    bold = r'<span style="font-weight: bold">(.*?)</span>'
    commands = re.sub(bold, r"**\1**", commands)
    commands = re.sub(r"<span [^>]*>(.*?)</span>", r"`\1`", commands)
    commands = commands.replace("&#x27;", "'").replace("&quot;", '"')
    commands = re.sub(r"\*_\w+\.npy", r"`\g<0>`", commands)
    return _fill_template("cli", {"commands": f"#{commands.strip()}"})


def _use_whole_summaries(group: Any) -> None:
    """Keep typer from cutting the summaries in lists of commands after 45 letters."""
    for command in group.commands.values():
        command.short_help = command.help.split("\n\n")[0]
        if hasattr(command, "commands"):
            _use_whole_summaries(command)


def write_configuration_page() -> str:
    """Return the page with every setting of a decoder_config.yml."""
    example = (DOCS / "templates" / "configuration.txt").read_text(encoding="utf-8")
    comments = dict(re.findall(r"^ *(\w+):.*?  # (.+)$", example, re.M))
    config = TrainingConfig()
    sections = {name: value for name, value in config if isinstance(value, BaseModel)}
    tables = {
        name: _write_table(type(section), set(), comments)
        for name, section in sections.items()
    }
    tables["general"] = _write_table(TrainingConfig, set(sections), comments)
    page = _fill_template("configuration", tables)
    # The tables below the example say what its lines mean.
    return re.sub(r"^( *\w+:.*?)  # .+$", r"\1", page, flags=re.M)


def _write_table(
    model: type[BaseModel], left_out: set[str], comments: dict[str, str]
) -> str:
    """Return a table with a row for every field of model that is not left_out."""
    allowed = model.model_json_schema()["properties"]
    lines = ["| Setting | Default | Allowed values | Meaning |", "|-|-|-|-|"]
    for name, field in model.model_fields.items():
        if name in left_out:
            continue
        meaning = field.description
        if meaning is None or name in EXPLAINED_IN_EXAMPLE:
            meaning = comments[name]
        meaning = meaning[0].upper() + meaning[1:].removesuffix(".")
        default = field.get_default(call_default_factory=True)
        default = json.dumps(default, default=str)
        values = _describe_values(allowed[name])
        lines.append(f"| `{name}` | `{default}` | {values} | {meaning} |")
    return "\n".join(lines)


def _describe_values(schema: dict[str, Any]) -> str:
    """Say in words which values a JSON schema allows."""
    if "anyOf" in schema:
        return " or ".join(map(_describe_values, schema["anyOf"]))
    if "enum" in schema:
        return ", ".join(f"`{json.dumps(value)}`" for value in schema["enum"])
    if schema["type"] == "array":
        if "prefixItems" in schema:
            return "pair of numbers"
        items = _describe_values(schema["items"])
        return "list of " + re.sub(r"^\w+", r"\g<0>s", items)
    words = {
        "boolean": "`true` or `false`",
        "integer": "whole number",
        "number": "number",
        "string": "text",
        "null": "`null`",
        "object": "`number: name` lines",
    }
    limits = {
        "minimum": "at least",
        "exclusiveMinimum": "above",
        "maximum": "at most",
        "exclusiveMaximum": "below",
    }
    found = [f"{word} {schema[key]:g}" for key, word in limits.items() if key in schema]
    return f"{words[schema['type']]} {', '.join(found)}".strip()


def _fill_template(name: str, parts: dict[str, str]) -> str:
    template = (DOCS / "templates" / f"{name}.txt").read_text(encoding="utf-8")
    return Template(template).substitute(parts)


# The pages, by their path in docs, and what writes them.
PAGES = {
    "reference/cli.md": write_cli_page,
    "reference/configuration.md": write_configuration_page,
}

if __name__ == "__main__":
    for path, write_page in PAGES.items():
        (DOCS / path).write_text(write_page(), encoding="utf-8")
