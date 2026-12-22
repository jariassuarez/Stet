import json
import threading
from unittest.mock import MagicMock

import pytest
from openai import APIConnectionError, APIError, APITimeoutError, RateLimitError

from stet.llm import OpenAILLMClient, RequestCancelledError, retry_api_call
from stet.models import CorrectedChapter, FidelityCheck, ReviewVerdict


class TestRetryApiCall:
    def test_success_no_retry(self, mocker):
        def mock_func(arg):
            return "success"

        decorated = retry_api_call(max_retries=3)(mock_func)
        result = decorated("arg")
        assert result == "success"

    def test_retry_on_connection_error(self, mocker):
        call_count = 0

        def mock_func():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise APIConnectionError(request=MagicMock())
            return "success"

        decorated = retry_api_call(max_retries=3)(mock_func)
        mocker.patch("stet.llm.time.sleep")
        result = decorated()
        assert result == "success"
        assert call_count == 2

    def test_retry_on_timeout_error(self, mocker):
        call_count = 0

        def mock_func():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise APITimeoutError(request=MagicMock())
            return "success"

        decorated = retry_api_call(max_retries=3)(mock_func)
        mocker.patch("stet.llm.time.sleep")
        result = decorated()
        assert result == "success"
        assert call_count == 2

    def test_retry_on_rate_limit(self, mocker):
        call_count = 0

        def mock_func():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RateLimitError("rate limit", response=MagicMock(), body=None)
            return "success"

        decorated = retry_api_call(max_retries=3)(mock_func)
        mocker.patch("stet.llm.time.sleep")
        result = decorated()
        assert result == "success"
        assert call_count == 2

    def test_retry_on_api_error_502(self, mocker):
        call_count = 0

        def mock_func():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                exc = APIError("bad gateway", request=MagicMock(), body=None)
                exc.status_code = 502
                raise exc
            return "success"

        decorated = retry_api_call(max_retries=3)(mock_func)
        mocker.patch("stet.llm.time.sleep")
        result = decorated()
        assert result == "success"
        assert call_count == 2

    def test_no_retry_on_api_error_400(self, mocker):
        def mock_func():
            exc = APIError("bad request", request=MagicMock(), body=None)
            exc.status_code = 400
            raise exc

        decorated = retry_api_call(max_retries=3)(mock_func)
        with pytest.raises(APIError):
            decorated()

    def test_exhausts_retries(self, mocker):
        call_count = 0

        def mock_func():
            nonlocal call_count
            call_count += 1
            raise APIConnectionError(request=MagicMock())

        decorated = retry_api_call(max_retries=2)(mock_func)
        mocker.patch("stet.llm.time.sleep")
        with pytest.raises(APIConnectionError):
            decorated()
        assert call_count == 2


class TestOpenAILLMClient:
    @pytest.fixture
    def mock_openai(self, mocker):
        return mocker.patch("stet.llm.OpenAI")

    @pytest.fixture
    def client(self, mock_openai):
        return OpenAILLMClient(base_url="http://test", api_key="key", model="test-model")

    def _make_parsed_message(self, parsed):
        msg = MagicMock(refusal=None)
        msg.parsed = parsed
        msg.content = None
        return msg

    def _make_content_message(self, content):
        msg = MagicMock(refusal=None)
        msg.parsed = None
        msg.content = content
        return msg

    def test_correct_parsed_response(self, client, mock_openai):
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message = self._make_parsed_message(
            CorrectedChapter(paragraphs=["corrected1", "corrected2"])
        )
        mock_openai.return_value.chat.completions.parse.return_value = mock_response

        result = client.correct("original text")
        assert result == ["corrected1", "corrected2"]

    def test_correct_fallback_json(self, client, mock_openai):
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message = self._make_content_message(json.dumps({"paragraphs": ["p1", "p2"]}))
        mock_openai.return_value.chat.completions.parse.return_value = mock_response

        result = client.correct("original text")
        assert result == ["p1", "p2"]

    def test_correct_empty_response(self, client, mock_openai):
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        msg = MagicMock(refusal=None)
        msg.parsed = None
        msg.content = None
        mock_response.choices[0].message = msg
        mock_openai.return_value.chat.completions.parse.return_value = mock_response

        result = client.correct("original text")
        assert result == []

    def test_correct_invalid_json_fallback(self, client, mock_openai):
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message = self._make_content_message("not json")
        mock_openai.return_value.chat.completions.parse.return_value = mock_response

        with pytest.raises(RuntimeError, match="Failed to parse correction response"):
            client.correct("original text")

    @pytest.mark.parametrize("structured", [True, False])
    @pytest.mark.parametrize("reverse", [True, False])
    def test_review_includes_only_glossary_terms_in_the_pair(self, mock_openai, structured, reverse):
        client = OpenAILLMClient(
            "http://test",
            "key",
            "m",
            language="Spanish",
            glossary={"Mr Fox": "Sr. Zorro", "Art": "Arte", "黒鉄": "Kurogane", "Absent": "Ausente"},
            style_guide="Use formal address.",
            structured_output=structured,
        )
        pair = ("Mr Fox started.", "El Sr. Zorro empezó.")
        if reverse:
            pair = pair[::-1]
        verdict = ReviewVerdict(
            better="TEXT_A" if reverse else "TEXT_B",
            text_a_quality="A",
            text_b_quality="B",
            comparison="One translation.",
            reasoning="Spanish.",
            recommendation="",
        )
        completions = mock_openai.return_value.chat.completions
        request = completions.parse if structured else completions.create
        message = self._make_content_message(verdict.model_dump_json())
        request.return_value.choices = [MagicMock(message=message)]

        assert client.review(*pair) == verdict
        system, user = request.call_args.kwargs["messages"]
        assert "Mr Fox -> Sr. Zorro" in system["content"]
        assert "Art -> Arte" not in system["content"]
        assert "Absent" not in system["content"]
        assert "Spanish" in system["content"] and "Use formal address." in system["content"]
        assert user["content"].index(pair[0]) < user["content"].index(pair[1])

        client.review("黒鉄が来た。", "Llegó Kurogane.")
        next_system = request.call_args.kwargs["messages"][0]["content"]
        assert "黒鉄 -> Kurogane" in next_system
        assert "Mr Fox" not in next_system

    def test_review_parsed_response(self, client, mock_openai):
        verdict = ReviewVerdict(
            better="TEXT_B",
            reasoning="Better flow.",
            text_a_quality="Poor",
            text_b_quality="Good",
            comparison="Improved.",
            recommendation="Improve transitions.",
        )
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message = self._make_parsed_message(verdict)
        mock_openai.return_value.chat.completions.parse.return_value = mock_response

        result = client.review("text_a", "text_b")
        assert result.better == "TEXT_B"
        assert result.reasoning == "Better flow."

    def test_review_fallback_json(self, client, mock_openai):
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message = self._make_content_message(
            json.dumps(
                {
                    "better": "TEXT_A",
                    "reasoning": "Worse.",
                    "text_a_quality": "Good",
                    "text_b_quality": "Poor",
                    "comparison": "Worse.",
                    "recommendation": "Preserve tone.",
                }
            )
        )
        mock_openai.return_value.chat.completions.parse.return_value = mock_response

        result = client.review("text_a", "text_b")
        assert result.better == "TEXT_A"

    def test_review_empty_response(self, client, mock_openai):
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        msg = MagicMock(refusal=None)
        msg.parsed = None
        msg.content = None
        mock_response.choices[0].message = msg
        mock_openai.return_value.chat.completions.parse.return_value = mock_response

        with pytest.raises(RuntimeError, match="Review response contained no content"):
            client.review("text_a", "text_b")

    def test_check_fidelity_parsed_response(self, client, mock_openai):
        check = FidelityCheck(has_issues=True, issues="Names changed.", recommendation="Restore original names.")
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message = self._make_parsed_message(check)
        mock_openai.return_value.chat.completions.parse.return_value = mock_response

        result = client.check_fidelity("original", "corrected")
        assert result.has_issues is True
        assert result.issues == "Names changed."
        assert result.recommendation == "Restore original names."

    def test_check_fidelity_fallback_json(self, client, mock_openai):
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message = self._make_content_message(
            json.dumps({"has_issues": False, "issues": "", "recommendation": ""})
        )
        mock_openai.return_value.chat.completions.parse.return_value = mock_response

        result = client.check_fidelity("original", "corrected")
        assert result.has_issues is False
        assert result.issues == ""

    def test_check_fidelity_empty_response(self, client, mock_openai):
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        msg = MagicMock(refusal=None)
        msg.parsed = None
        msg.content = None
        mock_response.choices[0].message = msg
        mock_openai.return_value.chat.completions.parse.return_value = mock_response

        with pytest.raises(RuntimeError, match="Fidelity check response contained no content"):
            client.check_fidelity("original", "corrected")

    def test_correct_with_feedback_parsed(self, client, mock_openai):
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message = self._make_parsed_message(CorrectedChapter(paragraphs=["fixed"]))
        mock_openai.return_value.chat.completions.parse.return_value = mock_response

        result = client.correct_with_feedback("text", "feedback")
        assert result == ["fixed"]

    def test_correct_with_feedback_empty(self, client, mock_openai):
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        msg = MagicMock(refusal=None)
        msg.parsed = None
        msg.content = None
        mock_response.choices[0].message = msg
        mock_openai.return_value.chat.completions.parse.return_value = mock_response

        result = client.correct_with_feedback("text", "feedback")
        assert result == []


def test_retry_rejects_zero_attempts():
    with pytest.raises(ValueError, match="at least 1"):
        retry_api_call(max_retries=0)


def test_openai_client_passes_temperature_only_when_set(mocker):
    mock_openai = mocker.patch("stet.llm.OpenAI")
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    msg = MagicMock(refusal=None)
    msg.parsed = CorrectedChapter(paragraphs=["ok"])
    msg.content = None
    mock_response.choices[0].message = msg
    mock_openai.return_value.chat.completions.parse.return_value = mock_response

    default_client = OpenAILLMClient("http://test", "key", "m")
    default_client.correct("hello")
    call_kwargs = mock_openai.return_value.chat.completions.parse.call_args.kwargs
    assert "temperature" not in call_kwargs

    temp_client = OpenAILLMClient("http://test", "key", "m", temperature=0.3, language="Spanish", intensity="light")
    temp_client.correct("hello")
    call_kwargs = mock_openai.return_value.chat.completions.parse.call_args.kwargs
    assert call_kwargs["temperature"] == 0.3
    assert "Spanish" in call_kwargs["messages"][0]["content"]


def test_list_models_returns_sorted_unique_ids(mocker):
    from stet.llm import list_models

    mock_openai = mocker.patch("stet.llm.OpenAI")
    model_a = MagicMock(id="gpt-4.1")
    model_b = MagicMock(id="claude-3.7")
    model_dup = MagicMock(id="gpt-4.1")
    mock_page = MagicMock(data=[model_a, model_b, model_dup])
    mock_openai.return_value.__enter__.return_value.models.list.return_value = mock_page

    result = list_models("https://api.example/v1", "sk-test")
    assert result == ["claude-3.7", "gpt-4.1"]
    mock_openai.assert_called_once_with(
        base_url="https://api.example/v1",
        api_key="sk-test",
        max_retries=0,
        timeout=10.0,
    )


def test_openai_client_tracks_token_usage(mocker):
    from stet.llm import TokenUsage

    mock_openai = mocker.patch("stet.llm.OpenAI")
    resp1 = MagicMock()
    resp1.choices = [
        MagicMock(message=MagicMock(refusal=None, parsed=CorrectedChapter(paragraphs=["p1"]), content=None))
    ]
    resp1.usage = MagicMock(prompt_tokens=120, completion_tokens=80, total_tokens=200)

    resp2 = MagicMock()
    resp2.choices = [
        MagicMock(message=MagicMock(refusal=None, parsed=CorrectedChapter(paragraphs=["p2"]), content=None))
    ]
    resp2.usage = MagicMock(prompt_tokens=50, completion_tokens=40, total_tokens=90)

    mock_openai.return_value.chat.completions.parse.side_effect = [resp1, resp2]

    client = OpenAILLMClient("http://test", "key", "m")
    client.correct("one")
    client.correct("two")

    snap = client.usage_snapshot()
    assert snap == TokenUsage(prompt_tokens=170, completion_tokens=120, total_tokens=290, requests=2)
    combined = TokenUsage.combine(
        [snap, TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15, requests=1)]
    )
    assert combined == TokenUsage(prompt_tokens=180, completion_tokens=125, total_tokens=305, requests=3)


def test_retry_api_call_honors_retry_after_header(mocker):
    sleep_mock = mocker.patch("stet.llm.time.sleep")
    response = MagicMock()
    response.status_code = 429
    response.headers = {"Retry-After": "7"}
    rate_err = RateLimitError("rate limited", response=response, body=None)

    calls = 0

    @retry_api_call(max_retries=3)
    def flaky() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise rate_err
        return "ok"

    assert flaky() == "ok"
    sleep_mock.assert_called_once_with(7.0)


def test_openai_client_unstructured_fallback_strips_code_fences(mocker):
    mock_openai = mocker.patch("stet.llm.OpenAI")
    resp = MagicMock()
    resp.choices = [MagicMock(message=MagicMock(refusal=None, content='```json\n{"paragraphs": ["clean"]}\n```'))]
    resp.usage = MagicMock(prompt_tokens=20, completion_tokens=10, total_tokens=30)
    mock_openai.return_value.chat.completions.create.return_value = resp

    client = OpenAILLMClient("http://test", "key", "m", structured_output=False)
    result = client.correct("raw")

    assert result == ["clean"]
    mock_openai.return_value.chat.completions.create.assert_called_once()
    mock_openai.return_value.chat.completions.parse.assert_not_called()
    assert client.usage_snapshot().total_tokens == 30


def test_openai_client_extract_glossary(mocker):
    from stet.models import GlossaryEntry, GlossaryExtraction

    mock_openai = mocker.patch("stet.llm.OpenAI")
    resp = MagicMock()
    resp.choices = [
        MagicMock(
            message=MagicMock(
                refusal=None,
                parsed=GlossaryExtraction(
                    entries=[
                        GlossaryEntry(source="黒鉄", target="Kurogane"),
                        GlossaryEntry(source="  ", target="Blank"),
                        GlossaryEntry(source="Muramasa", target="Muramasa"),
                    ]
                ),
                content=None,
            )
        )
    ]
    resp.usage = None
    mock_openai.return_value.chat.completions.parse.return_value = resp

    client = OpenAILLMClient("http://test", "key", "m", language="English")
    extracted = client.extract_glossary("黒鉄 drew Muramasa.")
    assert extracted == {"黒鉄": "Kurogane", "Muramasa": "Muramasa"}


def test_strip_json_fences_handles_leading_prose(mocker):
    mock_openai = mocker.patch("stet.llm.OpenAI")
    resp = MagicMock()
    resp.choices = [
        MagicMock(
            message=MagicMock(
                refusal=None,
                content='Here is the edited output:\n```json\n{"paragraphs": ["clean"]}\n```\nHope this helps!',
            )
        )
    ]
    resp.usage = None
    mock_openai.return_value.chat.completions.create.return_value = resp

    client = OpenAILLMClient("http://test", "key", "m", structured_output=False)
    assert client.correct("raw") == ["clean"]


def test_retry_api_call_raises_request_cancelled_error_when_cancelled_during_backoff():
    import threading

    from stet.llm import RequestCancelledError

    cancel = threading.Event()
    cancel.set()

    class Dummy:
        _cancel_event = cancel

        @retry_api_call(max_retries=3)
        def call(self):
            raise APIConnectionError(request=MagicMock())

    with pytest.raises(RequestCancelledError):
        Dummy().call()


def test_openai_client_unstructured_strips_trailing_prose_after_json_object(mocker):
    mock_openai = mocker.patch("stet.llm.OpenAI")
    resp = MagicMock()
    resp.choices = [MagicMock(message=MagicMock(refusal=None, content='{"paragraphs": ["clean"]}\nHope this helps!'))]
    resp.usage = None
    mock_openai.return_value.chat.completions.create.return_value = resp

    client = OpenAILLMClient("http://test", "key", "m", structured_output=False)
    assert client.correct("raw") == ["clean"]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"language": "   "}, "Target language must not be empty"),
        ({"intensity": "extreme"}, "Invalid edit intensity"),
    ],
)
def test_openai_client_validates_prompts_before_constructing_client(mocker, kwargs, match):
    mock_openai = mocker.patch("stet.llm.OpenAI")

    with pytest.raises(ValueError, match=match):
        OpenAILLMClient("http://test", "key", "m", **kwargs)

    mock_openai.assert_not_called()


def test_openai_client_raises_before_calling_api_when_cancelled(mocker):
    mock_openai = mocker.patch("stet.llm.OpenAI")
    resp = MagicMock()
    resp.choices = [
        MagicMock(message=MagicMock(refusal=None, parsed=CorrectedChapter(paragraphs=["ok"]), content=None))
    ]
    resp.usage = None
    mock_openai.return_value.chat.completions.parse.return_value = resp

    cancel = threading.Event()
    cancel.set()
    client = OpenAILLMClient("http://test", "key", "m", cancel_event=cancel)

    with pytest.raises(RequestCancelledError):
        client.correct("hello")

    mock_openai.return_value.chat.completions.parse.assert_not_called()
    mock_openai.return_value.chat.completions.create.assert_not_called()


@pytest.mark.parametrize("wrapper", ["{}", "Here it is.\n```json\n{}\n```"])
def test_literal_backticks_in_valid_json_prose(mocker, wrapper):
    prose = "Type ```hello``` and press Enter."
    message = MagicMock(refusal=None, content=wrapper.format(json.dumps({"paragraphs": [prose]})))
    factory = mocker.patch("stet.llm.OpenAI")
    factory.return_value.chat.completions.create.return_value.choices = [MagicMock(message=message)]
    with OpenAILLMClient("https://example.invalid", "synthetic", "example", structured_output=False) as client:
        assert client.correct(prose) == [prose]


def test_translation_feedback_is_separate_from_book_text(mocker):
    factory = mocker.patch("stet.llm.OpenAI")
    request = factory.return_value.chat.completions.parse
    request.return_value.choices = [
        MagicMock(message=MagicMock(refusal=None, parsed=CorrectedChapter(paragraphs=["Premier"])))
    ]
    with OpenAILLMClient("http://test", "key", "m", mode="translation", language="French") as client:
        assert client.correct_with_feedback("First", "Include headings.") == ["Premier"]
    system, user = request.call_args.kwargs["messages"]
    instructions, delimiter, source = user["content"].partition("=== SOURCE PARAGRAPHS ===")
    assert delimiter and source.strip() == "First"
    assert "French" in instructions and "Include headings." in instructions
    assert "SOURCE PARAGRAPHS" in system["content"]


def test_translation_markers_allow_natural_word_order(mocker):
    factory = mocker.patch("stet.llm.OpenAI")
    request = factory.return_value.chat.completions.parse
    request.return_value.choices = [
        MagicMock(message=MagicMock(refusal=None, parsed=CorrectedChapter(paragraphs=["To ⟦1:Tokyo⟧."])))
    ]
    with OpenAILLMClient("http://test", "key", "m", mode="translation") as client:
        assert client.correct("⟦1:東京⟧へ。") == ["To ⟦1:Tokyo⟧."]
    system, user = request.call_args.kwargs["messages"]
    assert "word order" in system["content"]
    assert "⟦1:" in system["content"]
    assert "東京" in user["content"] and "東京" not in system["content"]


@pytest.mark.parametrize("structured", [True, False])
@pytest.mark.parametrize("mode", ["correction", "translation"])
def test_local_gemma_disables_reasoning_for_all_roles(mocker, structured, mode):
    import httpx
    from openai import OpenAI

    payloads = []
    replies = iter(
        [
            {"paragraphs": ["Bonjour."]},
            {"paragraphs": ["Bonjour."]},
            {
                "better": "TEXT_B",
                "text_a_quality": "",
                "text_b_quality": "",
                "comparison": "",
                "reasoning": "",
                "recommendation": "",
            },
            {"has_issues": False, "issues": "", "recommendation": "", "flagged_paragraphs": [], "issue_type": "none"},
            {"entries": []},
        ]
    )

    def respond(request):
        payloads.append(json.loads(request.content))
        message = {"role": "assistant", "content": json.dumps(next(replies))}
        return httpx.Response(
            200,
            json={
                "id": "example",
                "model": "google/gemma-4-e4b",
                "created": 0,
                "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            },
        )

    def factory(**kwargs):
        return OpenAI(http_client=httpx.Client(transport=httpx.MockTransport(respond)), **kwargs)

    mocker.patch("stet.llm.OpenAI", factory)
    with OpenAILLMClient(
        "http://127.0.0.1:1235/v1",
        "test",
        "google/gemma-4-e4b",
        language="French",
        mode=mode,
        structured_output=structured,
        temperature=0 if structured else None,
    ) as client:
        client.correct("Hello.")
        client.correct_with_feedback("Hello.", "Check the greeting.")
        client.review("Hello.", "Bonjour.")
        client.check_fidelity("Hello.", "Bonjour.")
        client.extract_glossary("Hello.")
    assert len(payloads) == 5
    assert [p.get("max_tokens") for p in payloads] == [512, 512, 768, 768, 1536]
    assert all(p.get("reasoning_effort") == "none" for p in payloads)
    assert all(p.get("logit_bias") == {"98": -100, "100": -100} for p in payloads)
    assert all(("temperature" in p) == structured for p in payloads)


@pytest.mark.parametrize(
    "url,model",
    [
        ("https://example.invalid/v1", "google/gemma-4-e4b"),
        ("http://localhost:1235/v1", "other-model"),
    ],
)
def test_unrelated_endpoints_keep_request_options(mocker, url, model):
    factory = mocker.patch("stet.llm.OpenAI")
    request = factory.return_value.chat.completions.parse
    request.return_value.choices = [
        MagicMock(message=MagicMock(refusal=None, parsed=CorrectedChapter(paragraphs=["OK"])))
    ]
    with OpenAILLMClient(url, "test", model) as client:
        assert client.correct("OK") == ["OK"]
    assert "reasoning_effort" not in request.call_args.kwargs
    assert "logit_bias" not in request.call_args.kwargs
    assert "max_tokens" not in request.call_args.kwargs


def test_translation_sends_explicit_paragraph_boundaries_excluding_context(mocker):
    from stet.chunking import format_chunk_with_context

    factory = mocker.patch("stet.llm.OpenAI")
    request = factory.return_value.chat.completions.parse
    request.return_value.choices = [
        MagicMock(message=MagicMock(refusal=None, parsed=CorrectedChapter(paragraphs=["Oui.", "Oui."])))
    ]
    source = ['"Yes."', '"Yes."']
    with OpenAILLMClient("http://test", "key", "m", mode="translation", language="French") as client:
        for previous in ([], ["Previous.", "Context."]):
            text = format_chunk_with_context(source, previous)
            if previous:
                client.correct_with_feedback(text, "Keep repeats.")
            else:
                client.correct(text)
            prompt = request.call_args.kwargs["messages"][1]["content"]
            instructions, _, body = prompt.partition("=== SOURCE PARAGRAPHS ===")
            assert "exactly 2 strings" in instructions
            assert json.loads(body) == source
            if previous:
                assert "Previous.\n\nContext." in instructions
                assert "Chapter text to edit" in instructions
                assert "Keep repeats." in instructions


def test_local_gemma_structured_translation_requires_every_paragraph_key(mocker):
    from stet.chunking import format_chunk_with_context

    factory = mocker.patch("stet.llm.OpenAI")
    request = factory.return_value.chat.completions.parse
    request.return_value.choices = [
        MagicMock(message=MagicMock(refusal=None, parsed=None, content='{"p2":"Fin","p1":"Oui","p0":"Oui"}'))
    ]
    text = format_chunk_with_context(["Yes", "Yes", "End"], ["Before"])
    with OpenAILLMClient(
        "http://localhost:1235/v1", "key", "gemma-4-e4b", mode="translation", language="French"
    ) as client:
        for feedback in (None, "Preserve both replies."):
            output = client.correct_with_feedback(text, feedback) if feedback else client.correct(text)
            assert output == ["Oui", "Oui", "Fin"]
            schema = request.call_args.kwargs["response_format"].model_json_schema()
            assert schema["required"] == ["p0", "p1", "p2"]
            assert schema["additionalProperties"] is False
            prompt = request.call_args.kwargs["messages"][1]["content"]
            instructions, _, body = prompt.partition("=== SOURCE PARAGRAPHS ===")
            assert json.loads(body) == {"p0": "Yes", "p1": "Yes", "p2": "End"}
            assert "Before" in instructions


def test_translation_keeps_blank_lines_inside_one_epub_paragraph(mocker):
    from stet.domain import Chapter
    from stet.services import CorrectionService

    factory = mocker.patch("stet.llm.OpenAI")
    request = factory.return_value.chat.completions.parse
    request.return_value.choices = [
        MagicMock(message=MagicMock(refusal=None, parsed=None, content='{"p0":"Oui","p1":"Fin"}'))
    ]
    chapter = Chapter(["Yes\n\nindeed.", "End"])
    with OpenAILLMClient(
        "http://localhost:1235/v1", "key", "gemma-4-e4b", mode="translation", language="French"
    ) as client:
        CorrectionService(client).correct(chapter)
    prompt = request.call_args.kwargs["messages"][1]["content"]
    assert json.loads(prompt.partition("=== SOURCE PARAGRAPHS ===")[2]) == {"p0": "Yes\n\nindeed.", "p1": "End"}
    assert chapter.corrected == ["Oui", "Fin"]


@pytest.mark.parametrize(
    "mode,model,structured",
    [
        ("correction", "m", True),
        ("correction", "google/gemma-4-e4b", True),
        ("translation", "google/gemma-4-e4b", True),
        ("translation", "m", False),
    ],
)
def test_editor_learns_without_extra_requests_and_refreshes_role_prompts(
    tmp_path, monkeypatch, mocker, mode, model, structured
):
    from stet.domain import Chapter
    from stet.glossary import LearnedGlossary
    from stet.services import CorrectionService

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    factory = mocker.patch("stet.llm.OpenAI")
    chat = factory.return_value.chat.completions
    request = chat.parse if structured else chat.create
    target = "York" if mode == "correction" else "Londres"
    result = (
        ["Lena met Mira in York.", "Goodbye."] if mode == "correction" else ["Lena rencontre Mira à Londres.", "Adieu."]
    )
    source = "York" if mode == "correction" else "London"
    names = LearnedGlossary(tmp_path / "book.epub", mode, "French")
    content = {"p0": result[0], "p1": result[1]} if model.startswith("google/") else {"paragraphs": result}
    content["names"] = [
        {"source": "Mira", "target": "Mira", "kind": "character"},
        {"source": source, "target": target, "kind": "place"},
        {"source": "Unknown", "target": "Mira", "kind": "character"},
    ]

    def reply(data):
        return MagicMock(choices=[MagicMock(message=MagicMock(parsed=None, refusal=None, content=json.dumps(data)))])

    request.side_effect = [
        reply(content),
        reply({"paragraphs": [target], "names": []}),
        reply(
            {
                "text_a_quality": "",
                "text_b_quality": "",
                "comparison": "",
                "better": "TEXT_B",
                "reasoning": "",
                "recommendation": "",
            }
        ),
        reply({"has_issues": False, "issues": "", "recommendation": ""}),
    ]
    with OpenAILLMClient(
        "http://localhost:1235/v1",
        "test",
        model,
        language="French",
        mode=mode,
        structured_output=structured,
        learned=names,
    ) as client:
        chapter = Chapter([f"Lena met Mira in {source}.", "Goodbye."])
        CorrectionService(client).correct(chapter)
        assert chapter.corrected == result
        assert request.call_count == 1
        assert names.entries == {}
        names.learn(chapter.paragraphs, chapter.corrected, chapter.proposed_names)
        assert names.entries == {"Mira": "Mira", source: target}
        if structured:
            schema = request.call_args.kwargs["response_format"].model_json_schema()
            assert "names" in schema["properties"]
            assert next(iter(schema["properties"])) == "names"
        client.correct(source)
        client.review(source, target)
        client.check_fidelity(source, target)
        for call in request.call_args_list[1:]:
            system = call.kwargs["messages"][0]["content"]
            assert f"{source} -> {target}" in system
            assert "Mira -> Mira" not in system


def test_malformed_name_does_not_discard_valid_prose_or_other_names():
    from stet.models import NamedChapter, translation_schema

    entries = [{"source": "Mira", "target": "Mira", "kind": "character"}, {"kind": "object"}, None]
    for schema, prose in (
        (NamedChapter, {"paragraphs": ["Mira."]}),
        (translation_schema(1, names=True), {"p0": "Mira."}),
    ):
        result = schema.model_validate({"names": entries, **prose})
        assert result.model_dump() == {"names": entries[:1], **prose}
        assert schema.model_validate({"names": None, **prose}).model_dump() == {"names": [], **prose}
        with pytest.raises(ValueError):
            schema.model_validate({"names": entries})


@pytest.mark.parametrize("structured", [True, False])
def test_local_gemma_editor_bounds_output_and_rejects_truncation(mocker, structured):
    import httpx
    from openai import OpenAI

    payloads = []

    def respond(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "example",
                "model": "gemma-4-e4b",
                "created": 0,
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "length",
                        "message": {"role": "assistant", "content": '{"paragraphs":["private"]}'},
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 6144, "total_tokens": 6194},
            },
        )

    def factory(**kwargs):
        return OpenAI(http_client=httpx.Client(transport=httpx.MockTransport(respond)), **kwargs)

    mocker.patch("stet.llm.OpenAI", factory)
    with OpenAILLMClient(
        "http://localhost:1235/v1", "test", "gemma-4-e4b", mode="translation", structured_output=structured
    ) as client:
        with pytest.raises(RuntimeError, match="output token limit") as exc:
            client.correct("abc " * 4000)
        assert "private" not in str(exc.value)
        assert len(payloads) == 1 and payloads[0]["max_tokens"] == 6144
        assert client.usage_snapshot().completion_tokens == 6144
