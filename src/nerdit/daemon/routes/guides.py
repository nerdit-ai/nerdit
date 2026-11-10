"""Agent guides: static Markdown shipped with this daemon. Mounted under /api only.

Reads only (no audit row, no idempotency) for any authenticated role: a guide
holds no machine or user data (D-GUI-4) and is never writable (D-GUI-3).
"""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from nerdit import __version__
from nerdit.daemon.errors import NerditError
from nerdit.mcp.guides import TOPICS, load_guides

router = APIRouter()


class GuideSummaryView(BaseModel):
    """One entry of the guide listing."""

    topic: str
    title: str
    summary: str


class GuideListView(BaseModel):
    """Every guide this daemon ships, in reading order."""

    daemon_version: str
    guides: list[GuideSummaryView]


class GuideView(BaseModel):
    """One guide's Markdown."""

    topic: str
    title: str
    daemon_version: str
    markdown: str


@router.get("/guides", response_model=GuideListView, operation_id="list_guides")
async def list_guides() -> GuideListView:
    """List the agent guides: topic, title and when to read each."""
    return GuideListView(
        daemon_version=__version__,
        guides=[
            GuideSummaryView(topic=g.topic, title=g.title, summary=g.summary)
            for g in load_guides().values()
        ],
    )


@router.get("/guides/{topic}", response_model=GuideView, operation_id="get_guide")
async def get_guide(topic: str) -> GuideView:
    """Return one agent guide's Markdown; an unknown topic is 404 `guide.not_found`."""
    guide = load_guides().get(topic)
    if guide is None:
        # The caller's text is not echoed: the valid set is the useful answer.
        raise NerditError(
            404, "guide.not_found", "No guide by that topic.", hint="Topics: " + ", ".join(TOPICS)
        )
    return GuideView(
        topic=guide.topic, title=guide.title, daemon_version=__version__, markdown=guide.markdown
    )
