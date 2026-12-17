import json
import logging

import pytest
from fastapi import HTTPException

from rag.config import REFUSAL_MESSAGE
from rag.guardrails import MAX_QUESTION_CHARS, RATE_LIMIT_PER_MINUTE, clean_question, mask_pii
from tests.test_ask import CHUNKS, ask_with  # noqa: F401  (ask_with is a fixture)


def test_control_characters_are_stripped():
    assert clean_question("What is\x00 metastability?\x1b[0m\n") == "What is metastability?[0m"


@pytest.mark.parametrize("question", ["", " \x00\x07 "])
def test_empty_question_is_rejected(question):
    with pytest.raises(HTTPException) as error:
        clean_question(question)
    assert error.value.status_code == 400


def test_question_over_the_limit_is_400(ask_with):
    response, llm = ask_with({"question": "a" * (MAX_QUESTION_CHARS + 1)}, CHUNKS, "Answer [1].")
    assert response.status_code == 400
    assert llm.calls == []


def test_question_at_the_limit_is_accepted(ask_with):
    response, _ = ask_with({"question": "a" * MAX_QUESTION_CHARS}, CHUNKS, "Answer [1].")
    assert response.status_code == 200


def test_request_over_the_rate_limit_is_429(ask_with):
    for _ in range(RATE_LIMIT_PER_MINUTE):
        assert ask_with({"question": "q"}, CHUNKS, "Answer [1].")[0].status_code == 200
    response, _ = ask_with({"question": "q"}, CHUNKS, "Answer [1].")
    assert response.status_code == 429
    assert int(response.headers["Retry-After"]) > 0


def test_answer_without_a_valid_citation_is_refused(ask_with, caplog):
    with caplog.at_level(logging.WARNING):
        response, _ = ask_with({"question": "q"}, CHUNKS, "Metastability is an unstable state. See slide [9].")
    body = response.json()
    assert (body["answer"], body["refused"], body["guardrail"], body["citations"]) == (REFUSAL_MESSAGE, True, "no_citation", [])
    assert "guardrail=no_citation" in caplog.text


@pytest.mark.parametrize("text, masked", [
    ("Email john@example.com please", "Email [EMAIL] please"),
    ("Call 07700 900123 or +44 20 7946 0958", "Call [PHONE] or [PHONE]"),
    ("Is policy POL-12345678 covered?", "Is policy [REFERENCE] covered?"),
    ("What is 8'b0101_1101 in ELEC473?", "What is 8'b0101_1101 in ELEC473?"),
])
def test_personal_data_is_masked(text, masked):
    assert mask_pii(text) == masked


def test_log_line_masks_the_question_and_omits_the_answer(ask_with, caplog):
    with caplog.at_level(logging.INFO, logger="telemetry"):
        ask_with({"question": "I am john@example.com, what is metastability?"}, CHUNKS, "It is unstable [1].")
    line = json.loads(caplog.records[-1].message)
    assert line["question"] == "I am [EMAIL], what is metastability?"
    assert line["answer_chars"] == len("It is unstable [1].")
    assert "john@example.com" not in caplog.text and "It is unstable" not in caplog.text
    assert {"model", "prompt_version", "input_tokens", "output_tokens", "latency_ms", "cost_usd", "refused", "guardrail"} <= line.keys()
