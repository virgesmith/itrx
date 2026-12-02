"""Generate doc/apidoc.md from the `Itr` class's signatures and docstrings."""

import inspect
import re
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any, get_overloads

from itrx import Itr
from itrx import __version__ as itrx_version

method_template = """
### `{}`

```python
{}
```

{}
"""


def signatures(name: str, method: Callable[..., Any]) -> str:
    """The method's signature, or one per overload."""
    if sys.version_info < (3, 14):
        raise RuntimeError("introspect.py needs Python 3.14+ to format signatures")
    sigs = (inspect.signature(f, annotation_format=inspect.Format.STRING) for f in get_overloads(method) or [method])
    # class defaults would otherwise show as e.g. "<class 'bool'>"
    return "\n".join(name + re.sub(r"<class '(\w+)'>", r"\1", s.format(quote_annotation_strings=False)) for s in sigs)


def to_markdown(doc: str | None) -> str:
    """Render a Google-style docstring as markdown.

    Example (always the last section) becomes a code block; elsewhere indentation is replaced by hard line breaks, as
    markdown would otherwise make indented text a code block.
    """
    text, _, example = inspect.cleandoc(doc or "").partition("\nExample:\n")
    text = re.sub(r"^(\w+):$", r"**\1:**", text, flags=re.MULTILINE)
    text = re.sub(r"\n +- ", "\n- ", text)
    text = re.sub(r"\n +", "\\\n", text)
    if example:
        text = text.rstrip() + f"\n\n**Example:**\n\n```python\n{textwrap.dedent(example)}\n```"
    return text


def generate_apidoc(cls: type, file: Path) -> None:
    """Use Itr to introspect itself for methods and their docstrings and write them to a markdown file."""
    methods = (
        Itr(dir(cls))
        .filter(lambda m: m in ("__init__", "__iter__", "__next__") or not m.startswith("_"))
        .map(lambda m: (m, signatures(m, getattr(cls, m)), to_markdown(getattr(cls, m).__doc__)))
    )

    # render everything before opening the file, so that a failure doesn't leave it truncated
    text = (
        f"# `{cls.__name__}` v{itrx_version} class documentation\n\n"
        f"{to_markdown(cls.__doc__)}"
        "\n\n## Public methods\n"
        f"{methods.starmap(method_template.format).join()}"
    )
    file.write_text(text)


def main() -> None:
    """Entry point."""
    generate_apidoc(Itr, Path("./doc/apidoc.md"))


if __name__ == "__main__":
    main()
