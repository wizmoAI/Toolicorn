"""What the router reads for a tool, and what it returns."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from toolicorn.config.constants import DIRECT_ANSWER_CATEGORY


def tool_text(name: str, description: str) -> str:
    """What the encoder reads for a tool: "name: description".

    Tools given as plain descriptions (no real name) are read as the description alone.
    """
    if name and name != description:
        return f"{name}: {description}"
    return description


@dataclass(frozen=True, slots=True)
class Tool:
    """A tool the router can choose: in a dataset, given at inference, or a direct-answer tool of a router."""

    tool_id: str  # the name to call
    descriptions: tuple[str, ...]  # the first is the canonical one; the others are wordings used in training
    name: str = ""  # what the encoder reads before the description
    category: str | None = None  # "direct_answer" for a direct-answer tool
    source: str | None = None
    parameters: Mapping[str, Any] | None = None

    @classmethod
    def direct_answer(cls, name: str, description: str) -> "Tool":
        """A direct-answer tool (small talk, writing, ...) as a router stores it: known by its name."""
        return cls(tool_id=name, descriptions=(description,), name=name, category=DIRECT_ANSWER_CATEGORY)

    @property
    def is_direct(self) -> bool:
        """Whether this is a direct-answer tool (offered with every tool set)."""
        return self.category == DIRECT_ANSWER_CATEGORY

    @property
    def description(self) -> str:
        """The canonical description."""
        return self.descriptions[0]

    @property
    def text(self) -> str:
        """What the encoder reads: "name: canonical description" (a plain description is read as it is)."""
        return tool_text(self.name, self.description)

    def to_dict(self) -> dict[str, Any]:
        """The tool as it is stored in a dataset or tools file."""
        out: dict[str, Any] = {"tool_id": self.tool_id, "name": self.name, "descriptions": list(self.descriptions)}
        for key in ("category", "source", "parameters"):
            value = getattr(self, key)
            if value is not None:
                out[key] = value
        return out


@dataclass(frozen=True, slots=True)
class Route:
    """One ranked tool.

    probability: calibrated probability that this tool fits the request (independent per tool, the
    probabilities of a ranking need not sum to 1).
    """

    name: str
    probability: float
    description: str


@dataclass(frozen=True, slots=True)
class Decision:
    """What the router decided.

    tool: the tool to call, or None (nothing fits well enough). A direct-answer tool is a candidate like any other:
    if it wins, tool is that one and direct is True (the application answers itself in that style).
    best: the most probable candidate, also when it was not chosen.
    confidence: calibrated probability that `best` is the right one.
    ranking: the offered tools (without the direct-answer tools), most probable first.
    """

    tool: Route | None
    best: Route | None
    confidence: float
    direct: bool = False
    ranking: tuple[Route, ...] = ()

    @property
    def tool_name(self) -> str | None:
        """The name of the tool to call, or None for no tool."""
        return self.tool.name if self.tool else None
