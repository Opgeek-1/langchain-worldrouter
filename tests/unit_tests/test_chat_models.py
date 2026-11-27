"""Unit tests for ChatWorldRouter."""

import pytest
from langchain_tests.unit_tests import ChatModelUnitTests

from langchain_worldrouter import ChatWorldRouter
from langchain_worldrouter.chat_models import DEFAULT_API_BASE


class TestChatWorldRouterUnit(ChatModelUnitTests):
    @property
    def chat_model_class(self) -> type[ChatWorldRouter]:
        return ChatWorldRouter

    @property
    def chat_model_params(self) -> dict:
        return {"model": "deepseek-v4-flash", "api_key": "test-key"}

    @property
    def init_from_env_params(self) -> tuple[dict, dict, dict]:
        return (
            {
                "WORLDROUTER_API_KEY": "env-key",
                "WORLDROUTER_API_BASE": "https://example.test/v1",
            },
            {"model": "deepseek-v4-flash"},
            {"api_key": "env-key", "api_base": "https://example.test/v1"},
        )


def test_defaults_and_header() -> None:
    llm = ChatWorldRouter(model="deepseek-v4-flash", api_key="k")
    assert llm.api_base == DEFAULT_API_BASE
    assert str(llm.root_client.base_url).rstrip("/") == DEFAULT_API_BASE
    assert llm.root_client.default_headers["X-Title"] == "LangChain"
    assert llm._get_ls_params()["ls_provider"] == "worldrouter"


def test_does_not_use_openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WORLDROUTER_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-should-not-be-used")
    with pytest.raises(ValueError, match="WORLDROUTER_API_KEY"):
        ChatWorldRouter(model="deepseek-v4-flash")


def test_custom_header_kept() -> None:
    llm = ChatWorldRouter(model="m", api_key="k", default_headers={"X-Title": "MyApp"})
    assert llm.root_client.default_headers["X-Title"] == "MyApp"
