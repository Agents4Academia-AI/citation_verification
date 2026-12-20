import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from citation_verifier.backends.relevance_judge import LLMRelevanceJudge


def chunk(text="Evidence beyond the short report excerpt."):
    return [("reference", {"evidence": text, "members": [(0, "claim", "A claim.")]})]


def test_exact_prompts_and_response_are_saved_before_parsing(tmp_path, monkeypatch):
    judge = LLMRelevanceJudge(settings=SimpleNamespace(judge_audit_dir=tmp_path), mode="messages")
    seen = {}

    def answer(system, user, max_tokens):
        request = json.loads(next(tmp_path.glob("*/request.json")).read_text())
        assert request["system"] == system and request["user"] == user
        assert request["max_tokens"] == max_tokens
        seen.update(request)
        return "not valid JSON"

    monkeypatch.setattr(judge, "_run_messages", answer)
    judge._judge_citation_chunk(chunk())
    assert json.loads(next(tmp_path.glob("*/response.json")).read_text())["text"] == "not valid JSON"
    assert seen["evidence"][0]["claim_ids"] == ["claim"]
    assert seen["evidence"][0]["evidence_sha256"] == hashlib.sha256(chunk()[0][1]["evidence"].encode()).hexdigest()


def test_transport_error_retains_input_without_credentials(tmp_path, monkeypatch):
    judge = LLMRelevanceJudge(settings=SimpleNamespace(judge_audit_dir=tmp_path), mode="messages")

    def fail(*args):
        raise RuntimeError("secret-provider-header")

    monkeypatch.setattr(judge, "_run_messages", fail)
    with pytest.raises(RuntimeError):
        judge._judge_citation_chunk(chunk())
    assert json.loads(next(tmp_path.glob("*/error.json")).read_text()) == {"type": "RuntimeError"}
    assert "secret-provider-header" not in "".join(p.read_text() for p in tmp_path.glob("*/*.json"))


def test_parallel_identical_calls_keep_separate_records(tmp_path, monkeypatch):
    judge = LLMRelevanceJudge(settings=SimpleNamespace(judge_audit_dir=tmp_path), mode="messages")
    monkeypatch.setattr(judge, "_run_messages", lambda *args: "[]")
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: judge._judge_citation_chunk(chunk()), range(8)))
    assert len(list(tmp_path.glob("*/request.json"))) == 8
    assert len(list(tmp_path.glob("*/response.json"))) == 8


def test_no_configured_directory_keeps_direct_judge_network_free(monkeypatch):
    judge = LLMRelevanceJudge(mode="messages")
    monkeypatch.setattr(judge, "_run_messages", lambda *args: "[]")
    assert judge._judge_citation_chunk(chunk()) == {}


def test_sdk_path_records_the_same_application_input(tmp_path, monkeypatch):
    judge = LLMRelevanceJudge(settings=SimpleNamespace(judge_audit_dir=tmp_path), mode="query")
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", SimpleNamespace())
    monkeypatch.setattr("citation_verifier.backends.relevance_judge.apply_auth", lambda _: None)

    async def answer(sdk, system, user):
        request = json.loads(next(tmp_path.glob("*/request.json")).read_text())
        assert request["system"] == system and request["user"] == user
        assert request["transport"] == "query" and request["max_tokens"] is None
        return "[]"

    monkeypatch.setattr(judge, "_run_query", answer)
    assert judge._judge_citation_chunk(chunk()) == {}
    assert next(tmp_path.glob("*/response.json")).exists()


def test_the_audit_is_opt_in(monkeypatch):
    from citation_verifier.config import load_settings

    monkeypatch.delenv("JUDGE_AUDIT", raising=False)
    assert load_settings(env_file=None).judge_audit is False
    monkeypatch.setenv("JUDGE_AUDIT", "1")
    assert load_settings(env_file=None).judge_audit is True


def test_the_audit_records_the_temperature_sent(tmp_path):
    judge = LLMRelevanceJudge(settings=SimpleNamespace(judge_audit_dir=tmp_path), mode="messages")
    reply = SimpleNamespace(content=[SimpleNamespace(type="text", text="[]")], stop_reason="end_turn",
                            usage=SimpleNamespace(input_tokens=1, output_tokens=1))
    judge._client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kwargs: reply))
    judge._judge_citation_chunk(chunk())
    assert json.loads(next(tmp_path.glob("*/request.json")).read_text())["temperature"] == 0.0
    assert json.loads(next(tmp_path.glob("*/response.json")).read_text())["temperature_sent"] == 0.0
