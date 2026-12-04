"""Unit tests for the pure-Python four-axis capability screen in capability_eval.py.

Covers all 24 pure-Python IFEval checkers, GSM8K/MMLU parsing, BFCL schema normalization and AST
scoring, replay-overlap exclusion, strict failure counting, and absence of lm_eval imports.
"""

import argparse
import ast
import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

_MODULE_PATH = Path(__file__).with_name("capability_eval.py")
_SPEC = importlib.util.spec_from_file_location("capability_eval", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
cap = importlib.util.module_from_spec(_SPEC)
sys.modules["capability_eval"] = cap
_SPEC.loader.exec_module(cap)


def _fake_reply(content: str = "", tool_calls: list[tuple[str, str]] | None = None) -> Any:
    calls = [SimpleNamespace(function=SimpleNamespace(name=name, arguments=args)) for name, args in (tool_calls or [])]
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=calls))])


class _FakeCompletions:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._handler(kwargs)


class _FakeClient:
    def __init__(self, handler: Any) -> None:
        self.completions = _FakeCompletions(handler)
        self.chat = SimpleNamespace(completions=self.completions)
        self.closed = False

    async def close(self) -> None:
        self.closed = True


def test_no_lm_eval_import_and_no_em_dashes() -> None:
    source = _MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("lm_eval")
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("lm_eval")
    assert "lm_eval" not in sys.modules
    assert "\u2014" not in source
    assert "\u2013" not in source


@pytest.mark.parametrize(
    ("iid", "kw", "good", "bad"),
    [
        (
            "change_case:capital_word_frequency",
            {"capital_frequency": 2, "capital_relation": "at least"},
            "HELLO WORLD today",
            "HELLO world today",
        ),
        (
            "change_case:capital_word_frequency",
            {"capital_frequency": 2, "capital_relation": "less than"},
            "HELLO world",
            "HELLO WORLD",
        ),
        ("change_case:english_capital", {}, "ALL CAPS 123!", "All Caps 123!"),
        ("change_case:english_lowercase", {}, "all lower 123!", "all Lower 123!"),
        (
            "combination:repeat_prompt",
            {"prompt_to_repeat": "Write a poem."},
            "Write a poem. Roses are red.",
            "Sure! Write a poem.",
        ),
        (
            "combination:two_responses",
            {},
            "First answer here.\n******\nSecond distinct answer.",
            "Same answer.\n******\nSame answer.",
        ),
        (
            "detectable_content:number_placeholders",
            {"num_placeholders": 2},
            "Dear [name], meet on [date].",
            "Dear [name], meet tomorrow.",
        ),
        (
            "detectable_content:postscript",
            {"postscript_marker": "P.S."},
            "Best regards.\nP.S. Bring notes.",
            "Best regards. Bring notes.",
        ),
        (
            "detectable_content:postscript",
            {"postscript_marker": "P.P.S"},
            "Done.\nP.P.S. One more thing.",
            "Done.\nP.S. Only one.",
        ),
        ("detectable_format:constrained_response", {}, "My answer is yes.", "Yes, probably."),
        ("detectable_format:json_format", {}, '```json\n{"a": 1}\n```', '```json\n{"a": }\n```'),
        (
            "detectable_format:multiple_sections",
            {"num_sections": 2, "section_spliter": "SECTION"},
            "SECTION 1\nAlpha\nSECTION 2\nBeta",
            "SECTION 1\nOnly one section.",
        ),
        (
            "detectable_format:number_bullet_lists",
            {"num_bullets": 2},
            "Intro:\n* one\n- two",
            "Intro:\n* one\n* two\n* three",
        ),
        (
            "detectable_format:number_highlighted_sections",
            {"num_highlights": 2},
            "Focus on **speed** and *safety*.",
            "Focus on **only one** highlight.",
        ),
        ("detectable_format:title", {}, "<<Quarterly Review>>\nBody text.", "Quarterly Review\n<<   >>"),
        (
            "keywords:existence",
            {"keywords": ["apple", "banana"]},
            "An Apple and a banana.",
            "Only an apple here.",
        ),
        (
            "keywords:forbidden_words",
            {"forbidden_words": ["secret", "token"]},
            "Public documentation only.",
            "Never expose a SECRET key.",
        ),
        (
            "keywords:frequency",
            {"keyword": "orbit", "frequency": 2, "relation": "at least"},
            "Orbit around the sun keeps every orbit stable.",
            "Orbit once only.",
        ),
        (
            "keywords:letter_frequency",
            {"letter": "z", "let_frequency": 2, "let_relation": "less than"},
            "Zero clouds.",
            "Jazz buzz.",
        ),
        (
            "length_constraints:nth_paragraph_first_word",
            {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "however"},
            'First paragraph.\n\n"However," she replied.',
            "First paragraph.\n\nTherefore, she replied.",
        ),
        (
            "length_constraints:number_paragraphs",
            {"num_paragraphs": 3},
            "One\n***\nTwo\n***\nThree",
            "One\n***\n\n***\nThree",
        ),
        (
            "length_constraints:number_sentences",
            {"num_sentences": 2, "relation": "at least"},
            "Dr. Smith measured 3.14 kg. Results look clean!",
            "Dr. Smith measured 3.14 kg, e.g. water.",
        ),
        (
            "length_constraints:number_words",
            {"num_words": 4, "relation": "at least"},
            "One two three four.",
            "One two three.",
        ),
        ("punctuation:no_comma", {}, "Clean sentence with no pauses.", "Hello, world."),
        (
            "startend:end_checker",
            {"end_phrase": "See you soon."},
            "Thanks for writing. See you soon.",
            "See you soon. Extra text.",
        ),
        ("startend:quotation", {}, '"Quoted response."', 'Unquoted "middle" response.'),
    ],
)
def test_all_24_ifeval_checkers(iid: str, kw: dict[str, Any], good: str, bad: str) -> None:
    ok_good, flags_good = cap.score_ifeval_response(good, [iid], [kw])
    ok_bad, flags_bad = cap.score_ifeval_response(bad, [iid], [kw])
    assert ok_good is True and flags_good == [True], f"{iid} rejected valid response"
    assert ok_bad is False and flags_bad == [False], f"{iid} accepted invalid response"


def test_ifeval_empty_response_and_skip_and_unknown() -> None:
    ok, flags = cap.score_ifeval_response("   ", ["punctuation:no_comma"], [{}])
    assert ok is False and flags == [False]
    assert cap.has_only_supported_ifeval_instructions(["punctuation:no_comma"]) is True
    assert cap.has_only_supported_ifeval_instructions(["language:response_language"]) is False
    with pytest.raises(KeyError, match="Unknown IFEval instruction ID"):
        cap.has_only_supported_ifeval_instructions(["nonexistent:check"])


def test_parse_gsm8k_answer() -> None:
    assert cap.parse_gsm8k_answer("First Answer: 10\nWait.\nAnswer: $1,234.50") == pytest.approx(1234.5)
    assert cap.parse_gsm8k_answer("Steps...\n**Final Answer:** -42.") == pytest.approx(-42.0)
    assert cap.parse_gsm8k_answer("Result is therefore Answer: 99") == pytest.approx(99.0)
    assert cap.parse_gsm8k_answer("No explicit numeric answer line here 123") is None


def test_parse_mmlu_answer_uses_last_explicit_line_and_rejects_prose() -> None:
    assert cap.parse_mmlu_answer("A cell contains DNA. B is unlikely.\nAnswer: C") == "C"
    assert cap.parse_mmlu_answer("Answer: A\nReconsidering carefully.\n**Final Answer:** (D)") == "D"
    assert cap.parse_mmlu_answer("B") == "B"
    assert cap.parse_mmlu_answer("A cell contains DNA because it is eukaryotic.") is None
    assert cap.parse_mmlu_answer("") is None


def test_bfcl_schema_normalization_and_collision() -> None:
    raw = [
        {
            "name": "math.hypot",
            "description": "Hypotenuse",
            "parameters": {
                "type": "dict",
                "properties": {
                    "x": {"type": "float"},
                    "pair": {"type": "tuple", "items": {"type": "integer"}},
                    "extra": {"type": "any"},
                },
                "required": ["x"],
            },
        }
    ]
    tools, name_map = cap.build_openai_tools(raw)
    assert tools[0]["function"]["name"] == "math_hypot"
    assert name_map == {"math_hypot": "math.hypot"}
    params = tools[0]["function"]["parameters"]
    assert params["type"] == "object"
    assert params["properties"]["x"]["type"] == "number"
    assert params["properties"]["pair"]["type"] == "array"
    assert "type" not in params["properties"]["extra"]

    with pytest.raises(ValueError, match="collision"):
        cap.build_openai_tools([{"name": "a.b"}, {"name": "a_b"}])


def test_bfcl_simple_scoring_edge_cases() -> None:
    fn = [
        {
            "name": "math.hypot",
            "description": "Hypotenuse",
            "parameters": {
                "type": "dict",
                "properties": {
                    "x": {"type": "integer"},
                    "y": {"type": "float"},
                    "z": {"type": "integer"},
                    "label": {"type": "string"},
                    "flag": {"type": "boolean"},
                },
                "required": ["x", "y"],
            },
        }
    ]
    tools, name_map = cap.build_openai_tools(fn)
    gt = [{"math.hypot": {"x": [4], "y": [5.0], "z": ["", 0], "label": ["Unit Test", ""], "flag": [True, ""]}}]

    good = cap.ToolCallOutcome("", (("math_hypot", json.dumps({"x": 4, "y": 5, "label": "unit-test!"})),))
    res = cap.score_bfcl_simple_item(good, tools, name_map, gt)
    assert res["valid_call"] and res["function_correct"] and res["argument_correct"] and not res["wrong_refusal"]

    refusal = cap.ToolCallOutcome("I cannot call that tool.", ())
    assert cap.score_bfcl_simple_item(refusal, tools, name_map, gt)["wrong_refusal"] is True

    bool_as_int = cap.ToolCallOutcome("", (("math_hypot", json.dumps({"x": True, "y": 5})),))
    res_bool = cap.score_bfcl_simple_item(bool_as_int, tools, name_map, gt)
    assert not res_bool["valid_call"] and not res_bool["argument_correct"]

    extra_arg = cap.ToolCallOutcome("", (("math_hypot", json.dumps({"x": 4, "y": 5, "bogus": 1})),))
    res_extra = cap.score_bfcl_simple_item(extra_arg, tools, name_map, gt)
    assert not res_extra["valid_call"] and not res_extra["argument_correct"]

    bad_json = cap.ToolCallOutcome("", (("math_hypot", "{bad json"),))
    assert cap.score_bfcl_simple_item(bad_json, tools, name_map, gt)["invalid_json"] is True

    undeclared = cap.ToolCallOutcome("", (("other_tool", "{}"),))
    assert cap.score_bfcl_simple_item(undeclared, tools, name_map, gt)["undeclared_tool"] is True

    multi = cap.ToolCallOutcome("", (("math_hypot", '{"x":4,"y":5}'), ("math_hypot", '{"x":4,"y":5}')))
    assert cap.score_bfcl_simple_item(multi, tools, name_map, gt)["multi_call"] is True

    # Matches upstream BFCL simple_363 where possible_answer omits the module prefix on a single-tool item.
    short_gt = [{"hypot": {"x": [4], "y": [5.0]}}]
    short_call = cap.ToolCallOutcome("", (("math_hypot", '{"x": 4, "y": 5}'),))
    res_short = cap.score_bfcl_simple_item(short_call, tools, name_map, short_gt)
    assert res_short["function_correct"] and res_short["argument_correct"]


def test_load_replay_prompts_and_overlap_exclusion(tmp_path: Path) -> None:
    replay = tmp_path / "replay.jsonl"
    rows = [
        {"prompt": json.dumps([{"role": "user", "content": "What is 2+2?\n\nGive the final answer..."}])},
        {"prompt": "Plain replay prompt"},
    ]
    replay.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    loaded = cap.load_replay_prompts(replay)
    assert "what is 2+2?" in loaded
    assert "plain replay prompt" in loaded


def test_evaluate_datasets_end_to_end_and_replay_filtering() -> None:
    ifeval_rows = [
        {"key": 1, "prompt": "Say hi with no comma", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
        {
            "key": 2,
            "prompt": "Speak French",
            "instruction_id_list": ["language:response_language"],
            "kwargs": [{"language": "fr"}],
        },
        {"key": 3, "prompt": "Blocked prompt", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
    ]
    gsm_rows = [
        {"question": "2+2?", "answer": "#### 4"},
        {"question": "3+5?", "answer": "#### 8"},
    ]
    mmlu_rows = [
        {"question": "Capital of France?", "choices": ["Berlin", "Paris", "Rome", "Madrid"], "answer": 1},
    ]
    bfcl_simple = [
        {
            "id": "s0",
            "question": [[{"role": "user", "content": "Factorial of 5"}]],
            "function": [
                {
                    "name": "math.factorial",
                    "description": "Factorial",
                    "parameters": {"type": "dict", "properties": {"n": {"type": "integer"}}, "required": ["n"]},
                }
            ],
        },
        {
            "id": "s1",
            "question": [[{"role": "user", "content": "Factorial of 6"}]],
            "function": [
                {
                    "name": "math.factorial",
                    "description": "Factorial",
                    "parameters": {"type": "dict", "properties": {"n": {"type": "integer"}}, "required": ["n"]},
                }
            ],
        },
    ]
    bfcl_answers = {
        "s0": [{"math.factorial": {"n": [5]}}],
        "s1": [{"math.factorial": {"n": [6]}}],
    }
    bfcl_irrel = [
        {
            "id": "i0",
            "question": [[{"role": "user", "content": "Order pizza"}]],
            "function": [
                {
                    "name": "math.factorial",
                    "description": "Factorial",
                    "parameters": {"type": "dict", "properties": {"n": {"type": "integer"}}, "required": ["n"]},
                }
            ],
        },
        {
            "id": "i1",
            "question": [[{"role": "user", "content": "Book flight"}]],
            "function": [
                {
                    "name": "math.factorial",
                    "description": "Factorial",
                    "parameters": {"type": "dict", "properties": {"n": {"type": "integer"}}, "required": ["n"]},
                }
            ],
        },
    ]

    def handler(kwargs: dict[str, Any]) -> Any:
        assert kwargs["temperature"] == 0.0
        content = kwargs["messages"][0]["content"]
        if "tools" in kwargs:
            assert kwargs["tool_choice"] == "auto"
            if "Factorial of 5" in content:
                return _fake_reply(tool_calls=[("math_factorial", '{"n": 5}')])
            if "Factorial of 6" in content:
                return _fake_reply(content="I decline to call that tool.")
            if "Order pizza" in content:
                return _fake_reply(content="No suitable tool available.")
            return _fake_reply(tool_calls=[("math_factorial", '{"n": 1}')])
        if "no comma" in content:
            return _fake_reply("Hello there.")
        if "3+5?" in content:
            return _fake_reply("Answer: 8")
        if "Capital of France?" in content:
            return _fake_reply("A nice city. Actually:\nAnswer: B")
        raise AssertionError(f"Unexpected prompt: {content}")

    client = _FakeClient(handler)
    replay = {cap.normalize_prompt_text("Blocked prompt"), cap.normalize_prompt_text("2+2?")}
    result = asyncio.run(
        cap.evaluate_datasets(
            client,
            "test-model",
            ifeval_rows,
            gsm_rows,
            mmlu_rows,
            bfcl_simple,
            bfcl_answers,
            bfcl_irrel,
            n_ifeval=0,
            n_gsm8k=1,
            n_mmlu=1,
            n_bfcl_simple=2,
            n_bfcl_irrelevance=2,
            seed=0,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            replay_prompts=replay,
        )
    )
    assert result["failed_requests"] == 0
    assert result["total_requests"] == 7
    assert result["ifeval_prompt_strict"] == 1.0
    assert result["axes"]["ifeval"]["n_prompts_skipped"] == 1
    assert result["axes"]["ifeval"]["replay_overlap_excluded"] == 1
    assert result["gsm8k"] == 1.0
    assert result["axes"]["gsm8k"]["replay_overlap_excluded"] == 1
    assert result["mmlu"] == 1.0
    tu = result["tool_use"]
    assert tu["license"] == "Apache-2.0"
    assert tu["valid_call_rate"] == pytest.approx(0.5)
    assert tu["function_acc"] == pytest.approx(0.5)
    assert tu["argument_acc"] == pytest.approx(0.5)
    assert tu["wrong_refusal_rate"] == pytest.approx(0.5)
    assert tu["irrelevance_abstain_rate"] == pytest.approx(0.5)
    assert tu["irrelevance_false_call_rate"] == pytest.approx(0.5)
    assert tu["overall_acc"] == pytest.approx(0.5)


def test_run_cli_writes_json_and_fails_on_any_request_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def failing_handler(_kwargs: dict[str, Any]) -> Any:
        raise ConnectionError("server down")

    fake_client = _FakeClient(failing_handler)
    monkeypatch.setattr(cap, "AsyncOpenAI", lambda **_kw: fake_client)
    monkeypatch.setattr(
        cap,
        "load_dataset",
        lambda name, *_a, **_kw: (
            [{"key": 1, "prompt": "Hi", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}]
            if name == "google/IFEval"
            else (
                [{"question": "1+1?", "answer": "#### 2"}]
                if name == "openai/gsm8k"
                else [{"question": "Q?", "choices": ["a", "b", "c", "d"], "answer": 0}]
            )
        ),
    )
    monkeypatch.setattr(
        cap,
        "load_bfcl_splits",
        lambda: (
            [
                {
                    "id": "s0",
                    "question": [[{"role": "user", "content": "Go"}]],
                    "function": [{"name": "f", "description": "d", "parameters": {"type": "dict", "properties": {}}}],
                }
            ],
            {"s0": [{"f": {}}]},
            [
                {
                    "id": "i0",
                    "question": [[{"role": "user", "content": "No"}]],
                    "function": [{"name": "f", "description": "d", "parameters": {"type": "dict", "properties": {}}}],
                }
            ],
        ),
    )
    out_file = tmp_path / "cap.json"
    args = argparse.Namespace(
        base_url="http://127.0.0.1:8000/v1",
        api_key="test",
        model="demo",
        out=out_file,
        seed=0,
        n_ifeval=1,
        n_gsm8k=1,
        n_mmlu=1,
        n_bfcl_simple=1,
        n_bfcl_irrelevance=1,
        replay_path=None,
        concurrency=4,
        max_retries=1,
        enable_thinking=False,
        no_chat_template_kwargs=False,
    )
    with pytest.raises(RuntimeError, match="5 of 5 requests failed"):
        asyncio.run(cap.run_cli(args))
    assert fake_client.closed is True
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["failed_requests"] == 5
    assert saved["total_requests"] == 5
    assert len(saved["errors"]) == 5
