"""A model call that declined, or answered nothing, is not a call that worked.

Before this inspector, the only LLM-shaped signal was the stop reason. An
OpenAI refusal arrives with ``finish_reason: "stop"`` and the refusal in
``message.refusal``; an empty completion arrives with a normal stop too. Both
graded ``ok`` — and the skill and quickstart both said they didn't.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from papayya.durable.run import PapayyaRun
from papayya.durable.types import DurableRunConfig
from papayya.llm_extract import extract_llm_usage
from papayya.outcomes import inspect_result

USAGE_OAI = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
USAGE_ANT = {"input_tokens": 10, "output_tokens": 5}


def oai(message: dict, finish="stop", n=1) -> dict:
    return {"object": "chat.completion", "model": "gpt-4o-mini",
            "choices": [{"index": i, "message": message, "finish_reason": finish}
                        for i in range(n)],
            "usage": USAGE_OAI}


def ant(content: list, stop="end_turn") -> dict:
    return {"type": "message", "model": "claude-sonnet-5", "content": content,
            "stop_reason": stop, "usage": USAGE_ANT}


def verdict(response):
    return inspect_result(response, usage=extract_llm_usage(response))


@pytest.mark.parametrize("response,reason", [
    (oai({"role": "assistant", "content": None, "refusal": "I can't help with that."}), "llm_refusal"),
    (oai({"role": "assistant", "content": None}), "llm_empty_completion"),
    (oai({"role": "assistant", "content": "   \n"}), "llm_empty_completion"),
    (oai({"role": "assistant", "content": []}), "llm_empty_completion"),
    (ant([]), "llm_empty_completion"),
    (ant([{"type": "text", "text": ""}]), "llm_empty_completion"),
    (ant([{"type": "thinking", "thinking": "hmm"}]), "llm_empty_completion"),
    (ant([{"type": "text", "text": ""}], stop="refusal"), "llm_stop_reason:refusal"),
    (ant([{"type": "text", "text": "partial"}], stop="max_tokens"), "llm_stop_reason:max_tokens"),
])
def test_declined_or_empty_is_degraded(response, reason):
    assert verdict(response).status == "degraded"
    assert verdict(response).reason == reason


@pytest.mark.parametrize("response", [
    oai({"role": "assistant", "content": '{"label": "refund"}', "refusal": None}),
    oai({"role": "assistant", "content": None,
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "lookup", "arguments": "{}"}}]}),
    oai({"role": "assistant", "content": [{"type": "text", "text": "hi"}]}),
    ant([{"type": "thinking", "thinking": "..."}, {"type": "text", "text": "Answer."}]),
    ant([{"type": "tool_use", "id": "t1", "name": "lookup", "input": {}}], stop="tool_use"),
    # A correct answer that happens to apologise is an answer — no phrase matching.
    oai({"role": "assistant", "content": "I'm sorry, I can't find an order with that number."}),
])
def test_answers_stay_ok(response):
    assert verdict(response).status == "ok"


def test_sdk_objects_not_just_dicts():
    """The openai/anthropic SDKs return objects; the inspector reads attributes."""
    refusal = NS(model="gpt-4o-mini",
                 usage=NS(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                 choices=[NS(finish_reason="stop",
                             message=NS(content=None, refusal="No.", tool_calls=None))])
    assert verdict(refusal).reason == "llm_refusal"

    empty = NS(model="claude-sonnet-5", stop_reason="end_turn",
               usage=NS(input_tokens=10, output_tokens=0),
               content=[NS(type="text", text="")])
    assert verdict(empty).reason == "llm_empty_completion"


def test_a_steps_own_dict_is_not_read_as_a_completion():
    """No provider usage => not a provider response => this inspector abstains."""
    own = {"choices": [{"message": {"content": None}}], "label": "x"}
    assert verdict(own).status == "ok"


def test_through_a_real_llm_step():
    run = PapayyaRun(DurableRunConfig(agent="test-agent"))
    response = oai({"role": "assistant", "content": None, "refusal": "I can't."})
    run.llm_step("extract", lambda: response)()
    entry = run._cache["extract"]
    assert (entry.outcome_status, entry.outcome_reason) == ("degraded", "llm_refusal")
