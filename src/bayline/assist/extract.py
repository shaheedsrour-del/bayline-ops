"""Request an extraction from the model and check the reply."""

import json
from dataclasses import dataclass

from bayline.llm import ChatMessage, ChatRequest
from bayline.models import Topic
from bayline.tracking_numbers import is_valid, normalise

PROMPT = (
    'Return one JSON object only, with no code fences, with "primary_topic", "topics" '
    'and "tracking_numbers". '
    'Topics: status_question, delay, return, damage, address_change, claim_followup, '
    'billing, other. Return tracking numbers as a plain list of strings exactly as '
    'written in the message.'
)


class ParseError(ValueError):
    """The model's reply cannot be used."""


@dataclass(frozen=True)
class Extraction:
    primary_topic: Topic
    topics: tuple[Topic, ...]
    tracking_numbers: tuple[str, ...]
    invalid_tracking_mentions: tuple[str, ...]


def build_request(message) -> ChatRequest:
    """Build a request for one customer message."""
    return ChatRequest((ChatMessage("system", PROMPT), ChatMessage("user", message.body)))


def extract_raw(client, message) -> str:
    """Return the model's reply without interpreting it."""
    return client.complete(build_request(message)).text


def _read_object(raw: str) -> dict:
    """Read the first JSON object, ignoring any text or fences around it."""
    start = raw.find("{")
    if start == -1:
        raise ParseError("The reply has no JSON object")
    try:
        data, _ = json.JSONDecoder().raw_decode(raw, start)
    except (ValueError, RecursionError) as error:
        raise ParseError(f"The reply has broken JSON: {error}") from error
    return data


def parse_extraction(raw: str) -> Extraction:
    """Turn a model reply into checked fields."""
    data = _read_object(raw)
    topics = data.get("topics")
    numbers = data.get("tracking_numbers")
    if not isinstance(topics, list):
        raise ParseError('"topics" must be a list')
    if not isinstance(numbers, list) or not all(isinstance(n, str) for n in numbers):
        raise ParseError('"tracking_numbers" must be a list of strings')

    try:
        primary = Topic(data.get("primary_topic"))
        all_topics = {Topic(topic) for topic in topics} | {primary}
    except ValueError as error:
        raise ParseError(f"Unknown topic: {error}") from error

    cleaned = {normalise(number) for number in numbers}
    valid = {number for number in cleaned if is_valid(number)}
    return Extraction(
        primary_topic=primary,
        topics=tuple(sorted(all_topics)),
        tracking_numbers=tuple(sorted(valid)),
        invalid_tracking_mentions=tuple(sorted(cleaned - valid)),
    )


def extract(client, message) -> Extraction:
    """Ask the model about one message and check its reply."""
    return parse_extraction(extract_raw(client, message))