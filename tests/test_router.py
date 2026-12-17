"""route() and decide(): direct-answer tools, empty tool sets, the ranking in a decision (no model download)."""

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
import torch
from torch import nn

from toolicorn.config.constants import CONFIG_FILE
from toolicorn.errors import ConfigError, RouterFormatError
from toolicorn.model.router import FORMAT_VERSION, Toolicorn
from toolicorn.model.scorer import CalibratedScorer, Scorer
from toolicorn.model.tools import Tool


class StubRouter(Toolicorn):
    """A Toolicorn without an encoder: weather words score 2, "hi" with small talk 3, everything else -4."""

    def __init__(self, direct: Sequence[Tool] = (Tool.direct_answer("chat", "small talk"),)) -> None:
        nn.Module.__init__(self)
        CalibratedScorer.__init__(self)
        self.weight = nn.Parameter(torch.zeros(1))
        self.direct = list(direct)
        self.use_direct = True
        self.calls = 0

    def logits(self, queries: Sequence[str], candidates: Sequence[Sequence[str]]) -> torch.Tensor:
        self.calls += 1

        def score(q: str, c: str) -> float:
            if "weather" in c and "weather" in q:
                return 2.0
            return 3.0 if "small talk" in c and "hi" in q else -4.0

        return torch.tensor([[score(q, c) for c in row] for q, row in zip(queries, candidates, strict=True)])


TOOLS = {"get_weather": "weather forecast", "send_email": "send an email"}


def test_the_router_is_a_scorer() -> None:
    assert isinstance(StubRouter(), Scorer)


def test_decide_and_route_with_direct_answer_tools() -> None:
    router = StubRouter()
    assert [r.name for r in router.route("weather?", TOOLS)] == ["get_weather", "send_email"]
    decision = router.decide("weather?", TOOLS)
    assert decision.tool is not None and decision.tool.name == "get_weather" and not decision.direct
    assert [r.name for r in decision.ranking] == ["get_weather", "send_email"]  # without the direct-answer tools
    small_talk = router.decide("hi there", TOOLS)
    assert small_talk.direct and small_talk.tool is not None and small_talk.tool.name == "chat"


def test_an_empty_tool_set_is_not_scored() -> None:
    router = StubRouter(direct=())
    assert router.route("weather?", []) == []
    decision = router.decide("weather?", {})
    assert decision.tool is None and decision.best is None and decision.ranking == () and router.calls == 0


def test_with_no_tools_only_the_direct_answer_tools_compete() -> None:
    decision = StubRouter().decide("hi there", [])
    assert decision.direct and decision.tool is not None and decision.ranking == ()


def test_prepared_tools_give_the_same_answer() -> None:
    router = StubRouter()
    toolset = router.prepare_tools(TOOLS)
    assert router.decide("weather?", toolset) == router.decide("weather?", TOOLS)
    assert len(toolset) == 2


def test_a_lower_threshold_per_call() -> None:
    router = StubRouter()
    router.threshold = 0.99
    assert router.decide("weather?", TOOLS).tool is None
    assert router.decide("weather?", TOOLS, threshold=0.5).tool is not None


def test_other_formats_are_refused_before_loading_weights(tmp_path: Path) -> None:
    (tmp_path / CONFIG_FILE).write_text(json.dumps({"format_version": FORMAT_VERSION + 1}))
    with pytest.raises(RouterFormatError, match="retrain it"):
        Toolicorn.from_pretrained(tmp_path, device="cpu")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(RouterFormatError, match="has no"):
        Toolicorn.from_pretrained(empty, device="cpu")


def test_top_k_and_tool_name() -> None:
    router = StubRouter()
    assert len(router.route("weather?", TOOLS, top_k=1)) == 1
    with pytest.raises(ConfigError):
        router.route("weather?", TOOLS, top_k=0)
    assert router.decide("weather?", TOOLS).tool_name == "get_weather"
    router.threshold = 0.99
    assert router.decide("weather?", TOOLS).tool_name is None


def test_direct_answers_can_be_switched_off() -> None:
    router = StubRouter()
    assert router.decide("hi there", TOOLS).direct
    off = router.decide("hi there", TOOLS, direct=False)
    assert not off.direct and (off.tool is None or off.tool.name in TOOLS)
    router.use_direct = False
    assert not router.decide("hi there", TOOLS).direct
    assert router.decide("hi there", TOOLS, direct=True).direct


def test_a_tool_named_like_a_direct_answer_tool_is_an_error() -> None:
    with pytest.raises(ConfigError, match="direct-answer tool"):
        StubRouter().decide("hi", {"chat": "my own chat tool"})
    assert StubRouter().decide("hi", {"chat": "my own chat tool"}, direct=False).tool is None


def test_decide_many_equals_decide_one_by_one() -> None:
    router = StubRouter()
    queries = ["weather?", "hi there", "something else"]
    assert router.decide_many(queries, TOOLS) == [router.decide(q, TOOLS) for q in queries]
