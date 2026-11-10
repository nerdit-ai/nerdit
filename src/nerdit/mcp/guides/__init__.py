"""Static agent guides shipped with the daemon: read-only, identical for every caller.

A topic is only ever looked up in `TOPICS`; caller input never reaches a path.
"""

from __future__ import annotations

from functools import cache
from importlib.resources import files
from typing import NamedTuple

TOPICS = ("index", "app", "ai-model", "scheduled-job", "webhook", "ai-job", "secrets", "share")


class Guide(NamedTuple):
    """One guide: its title (first line), summary (second paragraph) and Markdown."""

    topic: str
    title: str
    summary: str
    markdown: str


@cache
def load_guides() -> dict[str, Guide]:
    """Read every shipped guide once, in `TOPICS` order, through `importlib.resources`."""
    guides = {}
    for topic in TOPICS:
        text = files(__name__).joinpath(f"{topic}.md").read_text(encoding="utf-8")
        paragraphs = text.split("\n\n")
        guides[topic] = Guide(
            topic=topic,
            title=paragraphs[0].removeprefix("# ").strip(),
            summary=" ".join(paragraphs[1].split()),
            markdown=text,
        )
    return guides
