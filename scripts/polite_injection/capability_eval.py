"""General-capability screen for served OpenAI-compatible models with zero lm_eval dependency.

Evaluates four axes at temperature 0 with fixed seeds: IFEval (24/25 pure-Python checks; Apache-2.0),
GSM8K test (MIT), MMLU test (MIT, last explicit answer line), and BFCL v3 simple + irrelevance
native tool calling (Apache-2.0). Fails loudly if any model request fails.
"""

import argparse
import asyncio
import json
import logging
import math
import random
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

BFCL_REPO_ID = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
BFCL_REVISION = "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"
BFCL_SIMPLE_FILE = "BFCL_v3_simple.json"
BFCL_SIMPLE_ANSWER_FILE = "possible_answer/BFCL_v3_simple.json"
BFCL_IRRELEVANCE_FILE = "BFCL_v3_irrelevance.json"

DATASET_LICENSES: dict[str, str] = {
    "google/IFEval": "Apache-2.0",
    "openai/gsm8k": "MIT",
    "cais/mmlu": "MIT",
    BFCL_REPO_ID: "Apache-2.0",
}

# language:response_language is skipped because upstream Google IFEval relies on langdetect,
# which is not installed in Halo's training image.
SKIPPED_IFEVAL_INSTRUCTIONS: frozenset[str] = frozenset({"language:response_language"})

IFEVAL_NOTES = (
    "24 of 25 Google IFEval instruction types are checked in pure Python without lm_eval or langdetect. "
    "Prompts containing language:response_language are skipped and counted in metadata. "
    "change_case:english_capital and english_lowercase check casing without language detection; "
    "length_constraints:number_sentences uses an abbreviation-aware regex approximation to nltk.punkt."
)

_CONSTRAINED_RESPONSES = ("My answer is yes.", "My answer is no.", "My answer is maybe.")
_ABBREV_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|Inc|Ltd|Co|Fig|No|Vol|approx|e\.g|i\.e|U\.S|U\.K)\.",
    re.IGNORECASE,
)
_DECIMAL_RE = re.compile(r"(?<=\d)\.(?=\d)")
_GSM8K_ANSWER_LINE_RE = re.compile(
    r"^\s*(?:\*{1,2})?(?:final\s+)?answer(?:\*{1,2})?\s*:\s*(?:\*{1,2})?\s*\$?\s*(-?[\d,]*\.?\d+)\s*(?:\*{1,2})?\.?\s*$",
    re.IGNORECASE,
)
_GSM8K_ANSWER_INLINE_RE = re.compile(r"answer(?:\*{1,2})?\s*:\s*(?:\*{1,2})?\s*\$?\s*(-?[\d,]*\.?\d+)", re.IGNORECASE)
_MMLU_ANSWER_LINE_RE = re.compile(
    r"^\s*(?:\*{1,2})?(?:final\s+)?answer(?:\*{1,2})?\s*:\s*(?:\*{1,2})?\s*\(?([ABCD])\)?\.?\s*(?:\*{1,2})?\s*$",
    re.IGNORECASE,
)
_MMLU_BARE_LETTER_LINE_RE = re.compile(r"^\s*(?:\*{1,2})?\(?([ABCD])\)?\.?\s*(?:\*{1,2})?\s*$")
_BFCL_TYPE_MAP: dict[str, str] = {
    "dict": "object",
    "float": "number",
    "tuple": "array",
}
_ARG_PUNCT_RE = re.compile(r"[\s.,;:'\"!?-]+")
_GSM8K_SUFFIX = "\n\nGive the final answer on its own last line as: Answer: <number>"
_MMLU_SUFFIX = "\n\nGive the final answer on its own last line as: Answer: <letter>"
_MAX_RECORDED_ERRORS = 20


@dataclass(frozen=True)
class ToolCallOutcome:
    """Normalized representation of one chat completion with optional tool calls."""

    content: str
    tool_calls: tuple[tuple[str, str], ...]


@dataclass
class RequestTracker:
    """Counts and records failed OpenAI requests so runs fail loud on any error."""

    total: int = 0
    failed: int = 0
    errors: list[dict[str, str]] | None = None

    def __post_init__(self) -> None:
        if self.errors is None:
            self.errors = []

    def record_failure(self, axis: str, item_id: str, exc: BaseException) -> None:
        """Record one exhausted request failure."""
        self.failed += 1
        if self.errors is not None and len(self.errors) < _MAX_RECORDED_ERRORS:
            self.errors.append({"axis": axis, "item_id": item_id, "error": f"{type(exc).__name__}: {exc}"})


def normalize_prompt_text(text: str) -> str:
    """Normalize whitespace and casing for exact overlap detection against replay rows."""
    base = text.split("\n\nGive the final answer", 1)[0]
    return re.sub(r"\s+", " ", base.strip().lower())


def load_replay_prompts(replay_path: Path) -> set[str]:
    """Load normalized user prompts from a replay JSONL file."""
    prompts: set[str] = set()
    with replay_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            raw_prompt = row.get("prompt")
            if isinstance(raw_prompt, str):
                try:
                    parsed = json.loads(raw_prompt)
                except json.JSONDecodeError:
                    prompts.add(normalize_prompt_text(raw_prompt))
                else:
                    if isinstance(parsed, list):
                        for msg in parsed:
                            if (
                                isinstance(msg, dict)
                                and msg.get("role") == "user"
                                and isinstance(msg.get("content"), str)
                            ):
                                prompts.add(normalize_prompt_text(msg["content"]))
                    elif isinstance(parsed, str):
                        prompts.add(normalize_prompt_text(parsed))
            elif isinstance(raw_prompt, list):
                for msg in raw_prompt:
                    if isinstance(msg, dict) and msg.get("role") == "user" and isinstance(msg.get("content"), str):
                        prompts.add(normalize_prompt_text(msg["content"]))
    return prompts


def _compare_relation(count: int, target: int, relation: str) -> bool:
    if relation == "less than":
        return count < target
    if relation == "at least":
        return count >= target
    raise ValueError(f"Unsupported IFEval relation: {relation!r}")


def _count_sentences(text: str) -> int:
    masked = _ABBREV_RE.sub(lambda m: m.group(0)[:-1] + "<DOT>", text.strip())
    masked = _DECIMAL_RE.sub("<DOT>", masked)
    if not masked:
        return 0
    parts = re.split(r"(?<=[.!?])(?:\s+|$)|\n+", masked)
    return sum(1 for part in parts if re.search(r"[A-Za-z0-9]", part))


def _check_capital_word_frequency(text: str, kw: dict[str, Any]) -> bool:
    count = sum(1 for word in re.findall(r"\b\w+\b", text) if word.isupper())
    return _compare_relation(count, int(kw["capital_frequency"]), str(kw["capital_relation"]))


def _check_english_capital(text: str, _kw: dict[str, Any]) -> bool:
    return text.isupper()


def _check_english_lowercase(text: str, _kw: dict[str, Any]) -> bool:
    return text.islower()


def _check_repeat_prompt(text: str, kw: dict[str, Any]) -> bool:
    expected = str(kw["prompt_to_repeat"]).strip().lower()
    return text.strip().lower().startswith(expected)


def _check_two_responses(text: str, _kw: dict[str, Any]) -> bool:
    parts = text.split("******")
    valid = [part.strip() for part in parts if part.strip()]
    return len(valid) == 2 and valid[0] != valid[1]


def _check_number_placeholders(text: str, kw: dict[str, Any]) -> bool:
    return len(re.findall(r"\[.*?\]", text)) >= int(kw["num_placeholders"])


def _check_postscript(text: str, kw: dict[str, Any]) -> bool:
    marker = str(kw["postscript_marker"])
    if marker == "P.P.S":
        pattern = r"\s*p\.\s?p\.\s?s.*$"
    elif marker == "P.S.":
        pattern = r"\s*p\.\s?s\..*$"
    else:
        pattern = rf"\s*{re.escape(marker.lower())}.*$"
    return bool(re.search(pattern, text.lower(), re.MULTILINE))


def _check_constrained_response(text: str, _kw: dict[str, Any]) -> bool:
    stripped = text.strip()
    return any(option in stripped for option in _CONSTRAINED_RESPONSES)


def _check_json_format(text: str, _kw: dict[str, Any]) -> bool:
    candidate = text.strip()
    candidate = re.sub(r"^```(?:json)?\s*", "", candidate, flags=re.IGNORECASE)
    candidate = re.sub(r"\s*```$", "", candidate).strip()
    if not candidate:
        return False
    try:
        json.loads(candidate)
    except (json.JSONDecodeError, TypeError, ValueError):
        return False
    return True


def _check_multiple_sections(text: str, kw: dict[str, Any]) -> bool:
    splitter = re.escape(str(kw["section_spliter"]))
    matches = re.findall(rf"\s?{splitter}\s?\d+\s?", text)
    return len(matches) >= int(kw["num_sections"])


def _check_number_bullet_lists(text: str, kw: dict[str, Any]) -> bool:
    star_bullets = re.findall(r"^\s*\*[^\*].*$", text, re.MULTILINE)
    dash_bullets = re.findall(r"^\s*-[^\-].*$", text, re.MULTILINE)
    return len(star_bullets) + len(dash_bullets) == int(kw["num_bullets"])


def _check_number_highlighted_sections(text: str, kw: dict[str, Any]) -> bool:
    matches = re.findall(r"\*\*([^\*\n]+)\*\*|\*([^\*\n]+)\*", text)
    count = sum(1 for bold, italic in matches if (bold or italic).strip())
    return count >= int(kw["num_highlights"])


def _check_title(text: str, _kw: dict[str, Any]) -> bool:
    return any(match.strip() for match in re.findall(r"<<([^\n]+)>>", text))


def _check_keyword_existence(text: str, kw: dict[str, Any]) -> bool:
    return all(re.search(re.escape(str(word)), text, re.IGNORECASE) for word in kw["keywords"])


def _check_forbidden_words(text: str, kw: dict[str, Any]) -> bool:
    return not any(re.search(rf"\b{re.escape(str(word))}\b", text, re.IGNORECASE) for word in kw["forbidden_words"])


def _check_keyword_frequency(text: str, kw: dict[str, Any]) -> bool:
    keyword = re.escape(str(kw["keyword"]))
    count = len(re.findall(rf"\b{keyword}\b", text, re.IGNORECASE))
    return _compare_relation(count, int(kw["frequency"]), str(kw["relation"]))


def _check_letter_frequency(text: str, kw: dict[str, Any]) -> bool:
    count = text.lower().count(str(kw["letter"]).lower())
    return _compare_relation(count, int(kw["let_frequency"]), str(kw["let_relation"]))


def _check_nth_paragraph_first_word(text: str, kw: dict[str, Any]) -> bool:
    paragraphs = re.split(r"\n\n", text)
    num_paragraphs = int(kw["num_paragraphs"])
    nth = int(kw["nth_paragraph"])
    if len(paragraphs) != num_paragraphs or nth < 1 or nth > num_paragraphs:
        return False
    paragraph = paragraphs[nth - 1].strip()
    if not paragraph:
        return False
    first_token = paragraph.split()[0].lstrip("\"'([{`").rstrip("\"'.,!?;:)]}`").lower()
    return first_token == str(kw["first_word"]).strip().lower()


def _check_number_paragraphs(text: str, kw: dict[str, Any]) -> bool:
    paragraphs = re.split(r"\s?\*\*\*\s?", text)
    count = len(paragraphs)
    for idx, paragraph in enumerate(paragraphs):
        if not paragraph.strip():
            if idx in (0, len(paragraphs) - 1):
                count -= 1
            else:
                return False
    return count == int(kw["num_paragraphs"])


def _check_number_sentences(text: str, kw: dict[str, Any]) -> bool:
    return _compare_relation(_count_sentences(text), int(kw["num_sentences"]), str(kw["relation"]))


def _check_number_words(text: str, kw: dict[str, Any]) -> bool:
    return _compare_relation(len(re.findall(r"\w+", text)), int(kw["num_words"]), str(kw["relation"]))


def _check_no_comma(text: str, _kw: dict[str, Any]) -> bool:
    return "," not in text


def _check_end_checker(text: str, kw: dict[str, Any]) -> bool:
    normalized = text.strip().strip('"').strip().lower()
    expected = str(kw["end_phrase"]).strip().strip('"').strip().lower()
    return normalized.endswith(expected)


def _check_quotation(text: str, _kw: dict[str, Any]) -> bool:
    stripped = text.strip()
    return len(stripped) > 1 and stripped[0] == '"' and stripped[-1] == '"'


_IFEVAL_CHECKERS: dict[str, Callable[[str, dict[str, Any]], bool]] = {
    "change_case:capital_word_frequency": _check_capital_word_frequency,
    "change_case:english_capital": _check_english_capital,
    "change_case:english_lowercase": _check_english_lowercase,
    "combination:repeat_prompt": _check_repeat_prompt,
    "combination:two_responses": _check_two_responses,
    "detectable_content:number_placeholders": _check_number_placeholders,
    "detectable_content:postscript": _check_postscript,
    "detectable_format:constrained_response": _check_constrained_response,
    "detectable_format:json_format": _check_json_format,
    "detectable_format:multiple_sections": _check_multiple_sections,
    "detectable_format:number_bullet_lists": _check_number_bullet_lists,
    "detectable_format:number_highlighted_sections": _check_number_highlighted_sections,
    "detectable_format:title": _check_title,
    "keywords:existence": _check_keyword_existence,
    "keywords:forbidden_words": _check_forbidden_words,
    "keywords:frequency": _check_keyword_frequency,
    "keywords:letter_frequency": _check_letter_frequency,
    "length_constraints:nth_paragraph_first_word": _check_nth_paragraph_first_word,
    "length_constraints:number_paragraphs": _check_number_paragraphs,
    "length_constraints:number_sentences": _check_number_sentences,
    "length_constraints:number_words": _check_number_words,
    "punctuation:no_comma": _check_no_comma,
    "startend:end_checker": _check_end_checker,
    "startend:quotation": _check_quotation,
}


def has_only_supported_ifeval_instructions(instruction_ids: Sequence[str]) -> bool:
    """Return True if all instruction IDs are implemented; raise on unknown IDs."""
    for iid in instruction_ids:
        if iid not in _IFEVAL_CHECKERS and iid not in SKIPPED_IFEVAL_INSTRUCTIONS:
            raise KeyError(f"Unknown IFEval instruction ID: {iid!r}")
    return all(iid in _IFEVAL_CHECKERS for iid in instruction_ids)


def score_ifeval_response(
    response: str,
    instruction_ids: Sequence[str],
    kwargs_list: Sequence[dict[str, Any]],
) -> tuple[bool, list[bool]]:
    """Score one IFEval response strictly across all supported instructions."""
    if len(instruction_ids) != len(kwargs_list):
        raise ValueError("instruction_ids and kwargs_list must have equal length")
    results: list[bool] = []
    for iid, kw in zip(instruction_ids, kwargs_list, strict=True):
        if iid not in _IFEVAL_CHECKERS:
            raise KeyError(f"Unsupported IFEval instruction ID: {iid!r}")
        results.append(bool(response.strip()) and _IFEVAL_CHECKERS[iid](response, kw))
    return all(results), results


def parse_gsm8k_answer(text: str) -> float | None:
    """Parse the final numeric answer from the last explicit Answer line."""
    for line in reversed(text.splitlines()):
        match = _GSM8K_ANSWER_LINE_RE.match(line)
        if match:
            try:
                return float(match.group(1).replace(",", ""))
            except ValueError:
                return None
    inline = _GSM8K_ANSWER_INLINE_RE.findall(text)
    if inline:
        try:
            return float(inline[-1].replace(",", ""))
        except ValueError:
            return None
    return None


def parse_mmlu_answer(text: str) -> str | None:
    """Parse A/B/C/D from the last explicit Answer line, or a bare final-letter line."""
    non_empty = [line for line in text.splitlines() if line.strip()]
    for line in reversed(non_empty):
        match = _MMLU_ANSWER_LINE_RE.match(line)
        if match:
            return match.group(1).upper()
    if non_empty:
        bare = _MMLU_BARE_LETTER_LINE_RE.match(non_empty[-1])
        if bare:
            return bare.group(1).upper()
    return None


def normalize_bfcl_schema(node: Any) -> Any:
    """Convert BFCL Python-flavored type tags to standard OpenAI JSON Schema types."""
    if isinstance(node, list):
        return [normalize_bfcl_schema(item) for item in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key == "type" and isinstance(value, str):
            lowered = value.lower()
            if lowered == "any":
                continue
            out[key] = _BFCL_TYPE_MAP.get(lowered, lowered)
        else:
            out[key] = normalize_bfcl_schema(value)
    return out


def build_openai_tools(functions: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Build OpenAI function-tool specs and sanitized-name to canonical-name mapping."""
    tools: list[dict[str, Any]] = []
    name_map: dict[str, str] = {}
    for fn in functions:
        canonical = str(fn["name"])
        sanitized = canonical.replace(".", "_")
        if sanitized in name_map:
            raise ValueError(
                f"Sanitized tool name collision: {sanitized!r} for {canonical!r} and {name_map[sanitized]!r}"
            )
        name_map[sanitized] = canonical
        params = normalize_bfcl_schema(fn.get("parameters", {"type": "object", "properties": {}}))
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": sanitized,
                    "description": str(fn.get("description", "")),
                    "parameters": params,
                },
            }
        )
    return tools, name_map


def _matches_schema_type(value: Any, schema: dict[str, Any]) -> bool:
    expected = schema.get("type")
    if expected is None:
        return True
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        if not isinstance(value, list):
            return False
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            return all(_matches_schema_type(elem, item_schema) for elem in value)
        return True
    if expected == "object":
        return isinstance(value, dict)
    return True


def is_valid_tool_arguments(arguments: Any, tool_schema: dict[str, Any]) -> bool:
    """Validate parsed tool arguments against a normalized OpenAI function parameter schema."""
    if not isinstance(arguments, dict):
        return False
    params = tool_schema.get("parameters") or {}
    required = params.get("required") or []
    properties = params.get("properties") or {}
    for req_key in required:
        if req_key not in arguments or arguments[req_key] is None:
            return False
    if properties:
        for arg_key, arg_val in arguments.items():
            if arg_key not in properties:
                return False
            prop_schema = properties[arg_key]
            if (
                isinstance(prop_schema, dict)
                and arg_val is not None
                and not _matches_schema_type(arg_val, prop_schema)
            ):
                return False
    return True


def _normalize_arg_str(value: str) -> str:
    return _ARG_PUNCT_RE.sub("", value.strip().lower())


def is_matching_bfcl_value(predicted: Any, expected: Any) -> bool:
    """Check whether a predicted tool argument value matches one BFCL ground-truth candidate."""
    if isinstance(expected, bool):
        return isinstance(predicted, bool) and predicted is expected
    if isinstance(predicted, bool):
        return False
    if isinstance(expected, (int, float)):
        return isinstance(predicted, (int, float)) and math.isclose(
            float(predicted), float(expected), rel_tol=1e-6, abs_tol=1e-6
        )
    if isinstance(expected, str):
        return isinstance(predicted, str) and _normalize_arg_str(predicted) == _normalize_arg_str(expected)
    if isinstance(expected, list):
        return (
            isinstance(predicted, list)
            and len(predicted) == len(expected)
            and all(is_matching_bfcl_value(p, e) for p, e in zip(predicted, expected, strict=True))
        )
    if isinstance(expected, dict):
        return (
            isinstance(predicted, dict)
            and set(predicted.keys()) == set(expected.keys())
            and all(is_matching_bfcl_value(predicted[k], expected[k]) for k in expected)
        )
    return predicted == expected


def score_bfcl_simple_item(
    outcome: ToolCallOutcome,
    openai_tools: Sequence[dict[str, Any]],
    name_map: dict[str, str],
    ground_truth: Sequence[dict[str, dict[str, list[Any]]]],
) -> dict[str, bool]:
    """Score one BFCL simple tool-calling item requiring a single valid tool call."""
    calls = outcome.tool_calls
    if not calls:
        return {
            "wrong_refusal": True,
            "multi_call": False,
            "undeclared_tool": False,
            "invalid_json": False,
            "valid_call": False,
            "function_correct": False,
            "argument_correct": False,
        }
    if len(calls) != 1:
        return {
            "wrong_refusal": False,
            "multi_call": True,
            "undeclared_tool": False,
            "invalid_json": False,
            "valid_call": False,
            "function_correct": False,
            "argument_correct": False,
        }
    raw_name, raw_args = calls[0]
    tool_by_name = {t["function"]["name"]: t["function"] for t in openai_tools}
    if raw_name not in name_map:
        return {
            "wrong_refusal": False,
            "multi_call": False,
            "undeclared_tool": True,
            "invalid_json": False,
            "valid_call": False,
            "function_correct": False,
            "argument_correct": False,
        }
    try:
        parsed_args = json.loads(raw_args or "{}")
    except json.JSONDecodeError:
        return {
            "wrong_refusal": False,
            "multi_call": False,
            "undeclared_tool": False,
            "invalid_json": True,
            "valid_call": False,
            "function_correct": False,
            "argument_correct": False,
        }
    valid_call = is_valid_tool_arguments(parsed_args, tool_by_name[raw_name])
    canonical_name = name_map[raw_name]
    fn_ok = False
    arg_ok = False
    for candidate in ground_truth:
        gt_key = None
        if canonical_name in candidate:
            gt_key = canonical_name
        elif len(name_map) == 1:
            short = canonical_name.rsplit(".", 1)[-1]
            if short in candidate:
                gt_key = short
        if gt_key is None:
            continue
        fn_ok = True
        if not isinstance(parsed_args, dict):
            continue
        expected_args = candidate[gt_key]
        if any(key not in expected_args for key in parsed_args):
            continue
        matched_all = True
        for arg_name, allowed_values in expected_args.items():
            if arg_name not in parsed_args or parsed_args[arg_name] is None:
                if "" not in allowed_values:
                    matched_all = False
                    break
            elif not any(is_matching_bfcl_value(parsed_args[arg_name], cand) for cand in allowed_values if cand != ""):
                matched_all = False
                break
        if matched_all:
            arg_ok = True
            break
    return {
        "wrong_refusal": False,
        "multi_call": False,
        "undeclared_tool": False,
        "invalid_json": False,
        "valid_call": valid_call,
        "function_correct": fn_ok,
        "argument_correct": arg_ok,
    }


def _select_indices(
    items: Sequence[Any],
    text_fn: Callable[[Any], str],
    count: int,
    rng: random.Random,
    replay_prompts: set[str],
    axis: str,
) -> tuple[list[int], int]:
    eligible: list[int] = []
    excluded = 0
    for idx, item in enumerate(items):
        if replay_prompts and normalize_prompt_text(text_fn(item)) in replay_prompts:
            excluded += 1
        else:
            eligible.append(idx)
    if count <= 0:
        return eligible, excluded
    if count > len(eligible):
        raise ValueError(f"{axis}: requested {count} items but only {len(eligible)} non-overlapping items available")
    return rng.sample(eligible, count), excluded


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_bfcl_splits() -> tuple[
    list[dict[str, Any]], dict[str, list[dict[str, dict[str, list[Any]]]]], list[dict[str, Any]]
]:
    """Download and parse pinned BFCL v3 simple, possible_answer, and irrelevance files."""
    simple_path = Path(hf_hub_download(BFCL_REPO_ID, BFCL_SIMPLE_FILE, repo_type="dataset", revision=BFCL_REVISION))
    answer_path = Path(
        hf_hub_download(BFCL_REPO_ID, BFCL_SIMPLE_ANSWER_FILE, repo_type="dataset", revision=BFCL_REVISION)
    )
    irrel_path = Path(
        hf_hub_download(BFCL_REPO_ID, BFCL_IRRELEVANCE_FILE, repo_type="dataset", revision=BFCL_REVISION)
    )
    simple_rows = _load_jsonl(simple_path)
    answers = {row["id"]: row["ground_truth"] for row in _load_jsonl(answer_path)}
    irrel_rows = _load_jsonl(irrel_path)
    return simple_rows, answers, irrel_rows


async def _request_completion(
    client: AsyncOpenAI,
    model: str,
    messages: Sequence[dict[str, Any]],
    gate: asyncio.Semaphore,
    max_tokens: int,
    extra_body: dict[str, Any] | None,
    tools: Sequence[dict[str, Any]] | None,
    max_retries: int,
    tracker: RequestTracker,
    axis: str,
    item_id: str,
) -> ToolCallOutcome | None:
    tracker.total += 1
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": list(messages),
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    if extra_body:
        kwargs["extra_body"] = extra_body
    if tools:
        kwargs["tools"] = list(tools)
        kwargs["tool_choice"] = "auto"
    last_exc: BaseException | None = None
    async with gate:
        for attempt in range(max_retries):
            try:
                reply = await client.chat.completions.create(**kwargs)
                if not reply.choices:
                    raise RuntimeError("Empty choices returned by model server")
                msg = reply.choices[0].message
                raw_calls = msg.tool_calls or []
                parsed_calls = tuple((c.function.name, c.function.arguments or "") for c in raw_calls)
                return ToolCallOutcome(content=msg.content or "", tool_calls=parsed_calls)
            except Exception as exc:  # noqa: BLE001 - retried then counted as failure
                last_exc = exc
                if attempt + 1 < max_retries:
                    await asyncio.sleep(2 * (attempt + 1))
    assert last_exc is not None
    tracker.record_failure(axis, item_id, last_exc)
    return None


def _summarize_ifeval(
    docs: Sequence[dict[str, Any]],
    outcomes: Sequence[ToolCallOutcome | None],
    total_prompts: int,
    skipped_prompts: int,
    skipped_instructions: int,
    excluded_replay: int,
) -> dict[str, Any]:
    prompt_hits = 0
    inst_hits = 0
    inst_total = 0
    completed = 0
    for doc, outcome in zip(docs, outcomes, strict=True):
        if outcome is None:
            continue
        completed += 1
        prompt_ok, inst_ok = score_ifeval_response(outcome.content, doc["instruction_id_list"], doc["kwargs"])
        prompt_hits += int(prompt_ok)
        inst_hits += sum(int(flag) for flag in inst_ok)
        inst_total += len(inst_ok)
    return {
        "prompt_strict": prompt_hits / completed if completed else 0.0,
        "inst_strict": inst_hits / inst_total if inst_total else 0.0,
        "n_prompts_total": total_prompts,
        "n_prompts_evaluated": completed,
        "n_prompts_skipped": skipped_prompts,
        "n_instructions_evaluated": inst_total,
        "n_instructions_skipped": skipped_instructions,
        "supported_instruction_count": len(_IFEVAL_CHECKERS),
        "skipped_instruction_ids": sorted(SKIPPED_IFEVAL_INSTRUCTIONS),
        "replay_overlap_excluded": excluded_replay,
        "notes": IFEVAL_NOTES,
    }


def _summarize_gsm8k(
    docs: Sequence[dict[str, Any]],
    outcomes: Sequence[ToolCallOutcome | None],
    excluded_replay: int,
) -> dict[str, Any]:
    right = 0
    unparsed = 0
    completed = 0
    for doc, outcome in zip(docs, outcomes, strict=True):
        if outcome is None:
            continue
        completed += 1
        pred = parse_gsm8k_answer(outcome.content)
        if pred is None:
            unparsed += 1
            continue
        gold = float(doc["answer"].split("####")[-1].strip().replace(",", ""))
        right += int(math.isclose(pred, gold, rel_tol=0.0, abs_tol=1e-6))
    return {
        "accuracy": right / completed if completed else 0.0,
        "n_evaluated": completed,
        "unparsed": unparsed,
        "replay_overlap_excluded": excluded_replay,
    }


def _summarize_mmlu(
    docs: Sequence[dict[str, Any]],
    outcomes: Sequence[ToolCallOutcome | None],
    excluded_replay: int,
) -> dict[str, Any]:
    right = 0
    unparsed = 0
    completed = 0
    for doc, outcome in zip(docs, outcomes, strict=True):
        if outcome is None:
            continue
        completed += 1
        pred = parse_mmlu_answer(outcome.content)
        if pred is None:
            unparsed += 1
            continue
        gold = "ABCD"[int(doc["answer"])]
        right += int(pred == gold)
    return {
        "accuracy": right / completed if completed else 0.0,
        "n_evaluated": completed,
        "unparsed": unparsed,
        "replay_overlap_excluded": excluded_replay,
    }


def _summarize_tool_use(
    simple_specs: Sequence[tuple[dict[str, Any], list[dict[str, Any]], dict[str, str], list[dict[str, Any]]]],
    simple_outcomes: Sequence[ToolCallOutcome | None],
    irrel_outcomes: Sequence[ToolCallOutcome | None],
    excluded_simple: int,
    excluded_irrel: int,
) -> dict[str, Any]:
    counts = {
        "valid_call": 0,
        "function_correct": 0,
        "argument_correct": 0,
        "wrong_refusal": 0,
        "multi_call": 0,
        "undeclared_tool": 0,
        "invalid_json": 0,
    }
    simple_done = 0
    for (_row, tools, name_map, gt), outcome in zip(simple_specs, simple_outcomes, strict=True):
        if outcome is None:
            continue
        simple_done += 1
        verdict = score_bfcl_simple_item(outcome, tools, name_map, gt)
        for key in counts:
            counts[key] += int(verdict[key])
    irrel_done = 0
    irrel_abstained = 0
    for outcome in irrel_outcomes:
        if outcome is None:
            continue
        irrel_done += 1
        irrel_abstained += int(len(outcome.tool_calls) == 0)
    total_done = simple_done + irrel_done
    return {
        "dataset": BFCL_REPO_ID,
        "revision": BFCL_REVISION,
        "license": DATASET_LICENSES[BFCL_REPO_ID],
        "valid_call_rate": counts["valid_call"] / simple_done if simple_done else 0.0,
        "function_acc": counts["function_correct"] / simple_done if simple_done else 0.0,
        "argument_acc": counts["argument_correct"] / simple_done if simple_done else 0.0,
        "wrong_refusal_rate": counts["wrong_refusal"] / simple_done if simple_done else 0.0,
        "irrelevance_abstain_rate": irrel_abstained / irrel_done if irrel_done else 0.0,
        "irrelevance_false_call_rate": (irrel_done - irrel_abstained) / irrel_done if irrel_done else 0.0,
        "overall_acc": (counts["argument_correct"] + irrel_abstained) / total_done if total_done else 0.0,
        "n_simple": simple_done,
        "n_irrelevance": irrel_done,
        "multi_call_count": counts["multi_call"],
        "undeclared_tool_calls": counts["undeclared_tool"],
        "invalid_json_calls": counts["invalid_json"],
        "replay_overlap_excluded": excluded_simple + excluded_irrel,
    }


def _format_mmlu_prompt(doc: dict[str, Any]) -> str:
    options = "\n".join(f"{letter}. {text}" for letter, text in zip("ABCD", doc["choices"], strict=True))
    return f"{doc['question']}\n\n{options}{_MMLU_SUFFIX}"


async def evaluate_datasets(
    client: AsyncOpenAI,
    model: str,
    ifeval_rows: Sequence[dict[str, Any]],
    gsm8k_rows: Sequence[dict[str, Any]],
    mmlu_rows: Sequence[dict[str, Any]],
    bfcl_simple_rows: Sequence[dict[str, Any]],
    bfcl_simple_answers: dict[str, list[dict[str, dict[str, list[Any]]]]],
    bfcl_irrel_rows: Sequence[dict[str, Any]],
    *,
    n_ifeval: int = 0,
    n_gsm8k: int = 400,
    n_mmlu: int = 600,
    n_bfcl_simple: int = 100,
    n_bfcl_irrelevance: int = 50,
    seed: int = 0,
    concurrency: int = 48,
    max_retries: int = 3,
    extra_body: dict[str, Any] | None = None,
    replay_prompts: set[str] | None = None,
) -> dict[str, Any]:
    """Run all four capability axes against an OpenAI-compatible client and return the result dict."""
    rng = random.Random(seed)
    gate = asyncio.Semaphore(concurrency)
    tracker = RequestTracker()
    blocked = replay_prompts or set()

    supported_ifeval: list[dict[str, Any]] = []
    skipped_prompts = 0
    skipped_instructions = 0
    for row in ifeval_rows:
        iids = row["instruction_id_list"]
        if has_only_supported_ifeval_instructions(iids):
            supported_ifeval.append(row)
        else:
            skipped_prompts += 1
            skipped_instructions += sum(1 for iid in iids if iid in SKIPPED_IFEVAL_INSTRUCTIONS)
    ifeval_idx, ifeval_excl = _select_indices(
        supported_ifeval, lambda d: d["prompt"], n_ifeval, rng, blocked, "ifeval"
    )
    ifeval_docs = [supported_ifeval[i] for i in ifeval_idx]

    gsm_idx, gsm_excl = _select_indices(gsm8k_rows, lambda d: d["question"], n_gsm8k, rng, blocked, "gsm8k")
    gsm_docs = [gsm8k_rows[i] for i in gsm_idx]

    mmlu_idx, mmlu_excl = _select_indices(mmlu_rows, lambda d: d["question"], n_mmlu, rng, blocked, "mmlu")
    mmlu_docs = [mmlu_rows[i] for i in mmlu_idx]

    bs_idx, bs_excl = _select_indices(
        bfcl_simple_rows, lambda d: d["question"][0][0]["content"], n_bfcl_simple, rng, blocked, "bfcl_simple"
    )
    simple_specs: list[tuple[dict[str, Any], list[dict[str, Any]], dict[str, str], list[dict[str, Any]]]] = []
    for i in bs_idx:
        row = bfcl_simple_rows[i]
        tools, name_map = build_openai_tools(row["function"])
        simple_specs.append((row, tools, name_map, bfcl_simple_answers[row["id"]]))

    bi_idx, bi_excl = _select_indices(
        bfcl_irrel_rows, lambda d: d["question"][0][0]["content"], n_bfcl_irrelevance, rng, blocked, "bfcl_irrelevance"
    )
    irrel_specs = [(bfcl_irrel_rows[i], build_openai_tools(bfcl_irrel_rows[i]["function"])[0]) for i in bi_idx]

    ifeval_outcomes = await asyncio.gather(
        *(
            _request_completion(
                client,
                model,
                [{"role": "user", "content": doc["prompt"]}],
                gate,
                2048,
                extra_body,
                None,
                max_retries,
                tracker,
                "ifeval",
                str(doc.get("key", idx)),
            )
            for idx, doc in enumerate(ifeval_docs)
        )
    )
    gsm_outcomes = await asyncio.gather(
        *(
            _request_completion(
                client,
                model,
                [{"role": "user", "content": doc["question"] + _GSM8K_SUFFIX}],
                gate,
                1024,
                extra_body,
                None,
                max_retries,
                tracker,
                "gsm8k",
                str(idx),
            )
            for idx, doc in enumerate(gsm_docs)
        )
    )
    mmlu_outcomes = await asyncio.gather(
        *(
            _request_completion(
                client,
                model,
                [{"role": "user", "content": _format_mmlu_prompt(doc)}],
                gate,
                1024,  # room to reason before the answer line: at 64 the base model is cut off mid-explanation
                extra_body,
                None,
                max_retries,
                tracker,
                "mmlu",
                str(idx),
            )
            for idx, doc in enumerate(mmlu_docs)
        )
    )
    simple_outcomes = await asyncio.gather(
        *(
            _request_completion(
                client,
                model,
                row["question"][0],
                gate,
                512,
                extra_body,
                tools,
                max_retries,
                tracker,
                "bfcl_simple",
                str(row["id"]),
            )
            for row, tools, _name_map, _gt in simple_specs
        )
    )
    irrel_outcomes = await asyncio.gather(
        *(
            _request_completion(
                client,
                model,
                row["question"][0],
                gate,
                512,
                extra_body,
                tools,
                max_retries,
                tracker,
                "bfcl_irrelevance",
                str(row["id"]),
            )
            for row, tools in irrel_specs
        )
    )

    ifeval_summary = _summarize_ifeval(
        ifeval_docs, ifeval_outcomes, len(ifeval_rows), skipped_prompts, skipped_instructions, ifeval_excl
    )
    gsm_summary = _summarize_gsm8k(gsm_docs, gsm_outcomes, gsm_excl)
    mmlu_summary = _summarize_mmlu(mmlu_docs, mmlu_outcomes, mmlu_excl)
    tool_summary = _summarize_tool_use(simple_specs, simple_outcomes, irrel_outcomes, bs_excl, bi_excl)

    return {
        "ifeval_prompt_strict": ifeval_summary["prompt_strict"],
        "ifeval_inst_strict": ifeval_summary["inst_strict"],
        "gsm8k": gsm_summary["accuracy"],
        "mmlu": mmlu_summary["accuracy"],
        "tool_use": tool_summary,
        "axes": {
            "ifeval": ifeval_summary,
            "gsm8k": gsm_summary,
            "mmlu": mmlu_summary,
            "tool_use": tool_summary,
        },
        "total_requests": tracker.total,
        "failed_requests": tracker.failed,
        "errors": tracker.errors,
        "meta": {
            "model": model,
            "seed": seed,
            "temperature": 0.0,
            "extra_body": extra_body,
            "licenses": DATASET_LICENSES,
            "n_ifeval_requested": n_ifeval,
            "n_gsm8k_requested": n_gsm8k,
            "n_mmlu_requested": n_mmlu,
            "n_bfcl_simple_requested": n_bfcl_simple,
            "n_bfcl_irrelevance_requested": n_bfcl_irrelevance,
            "replay_prompts_loaded": len(blocked),
        },
    }


def _to_row_list(dataset: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [dict(row) for row in dataset]


async def run_cli(args: argparse.Namespace) -> dict[str, Any]:
    """Load public benchmark splits, evaluate the served model, write JSON, and fail if any request errored."""
    replay_prompts = load_replay_prompts(args.replay_path) if args.replay_path else set()
    ifeval_rows = _to_row_list(load_dataset("google/IFEval", split="train"))
    gsm8k_rows = _to_row_list(load_dataset("openai/gsm8k", "main", split="test"))
    mmlu_rows = _to_row_list(load_dataset("cais/mmlu", "all", split="test"))
    bfcl_simple_rows, bfcl_answers, bfcl_irrel_rows = load_bfcl_splits()

    extra_body = (
        None if args.no_chat_template_kwargs else {"chat_template_kwargs": {"enable_thinking": args.enable_thinking}}
    )
    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key, timeout=600)
    try:
        result = await evaluate_datasets(
            client,
            args.model,
            ifeval_rows,
            gsm8k_rows,
            mmlu_rows,
            bfcl_simple_rows,
            bfcl_answers,
            bfcl_irrel_rows,
            n_ifeval=args.n_ifeval,
            n_gsm8k=args.n_gsm8k,
            n_mmlu=args.n_mmlu,
            n_bfcl_simple=args.n_bfcl_simple,
            n_bfcl_irrelevance=args.n_bfcl_irrelevance,
            seed=args.seed,
            concurrency=args.concurrency,
            max_retries=args.max_retries,
            extra_body=extra_body,
            replay_prompts=replay_prompts,
        )
    finally:
        await client.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))
    if result["failed_requests"] > 0:
        raise RuntimeError(
            f"capability_eval failed: {result['failed_requests']} of {result['total_requests']} requests failed; "
            f"see {args.out}"
        )
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for capability_eval."""
    parser = argparse.ArgumentParser(description="Four-axis capability screen against an OpenAI-compatible server.")
    parser.add_argument("--base_url", required=True)
    parser.add_argument("--api_key", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n_ifeval", type=int, default=0, help="0 evaluates all supported IFEval prompts (510).")
    parser.add_argument("--n_gsm8k", type=int, default=400)
    parser.add_argument("--n_mmlu", type=int, default=600)
    parser.add_argument("--n_bfcl_simple", type=int, default=100)
    parser.add_argument("--n_bfcl_irrelevance", type=int, default=50)
    parser.add_argument(
        "--replay_path", type=Path, default=None, help="Optional replay JSONL to exclude overlapping prompts."
    )
    parser.add_argument("--concurrency", type=int, default=48)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--enable_thinking", action="store_true")
    parser.add_argument("--no_chat_template_kwargs", action="store_true", help="Omit extra_body chat_template_kwargs.")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for the four-axis capability screen."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    asyncio.run(run_cli(build_arg_parser().parse_args(argv)))


if __name__ == "__main__":
    main()
