import inspect
import re
from pathlib import Path

from itrx import Itr
from itrx import __version__ as itrx_version

method_template = """
### `{}`

{}
"""


def to_markdown(doc: str | None) -> str:
    """Make a Google-style docstring render as markdown: a blank line after each section header (e.g. `Example:`)
    turns its indented body into a code block, rather than run-on paragraph text"""
    return re.sub(r"^(\w+):$", r"**\1:**\n", inspect.cleandoc(doc or ""), flags=re.MULTILINE)


def generate_apidoc(cls: type, file: Path) -> None:
    """
    Use Itr to introspect itself for methods and their docstrings and write them to a markdown file
    """
    methods = (
        Itr(dir(cls))
        .filter(lambda m: m in ("__init__", "__iter__", "__next__") or not m.startswith("_"))
        .map(lambda m: (m, to_markdown(getattr(cls, m).__doc__)))
    )

    with file.open("w") as fd:
        fd.write(f"# `{cls.__name__}` v{itrx_version} class documentation\n\n")
        fd.write(to_markdown(cls.__doc__))
        fd.write("\n\n## Public methods\n")
        fd.write(methods.starmap(method_template.format).join())


def main() -> None:
    "Entry point"
    generate_apidoc(Itr, Path("./doc/apidoc.md"))


if __name__ == "__main__":
    main()
