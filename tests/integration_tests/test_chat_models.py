"""Standard LangChain integration tests. Needs WORLDROUTER_API_KEY."""

import os

from langchain_tests.integration_tests import ChatModelIntegrationTests

from langchain_worldrouter import ChatWorldRouter

MODEL = os.environ.get("WORLDROUTER_TEST_MODEL", "deepseek-v4-flash")


class TestChatWorldRouterIntegration(ChatModelIntegrationTests):
    @property
    def chat_model_class(self) -> type[ChatWorldRouter]:
        return ChatWorldRouter

    @property
    def chat_model_params(self) -> dict:
        return {"model": MODEL, "temperature": 0}

    @property
    def supports_json_mode(self) -> bool:
        return True

    @property
    def supports_image_inputs(self) -> bool:
        return MODEL.startswith("gemini")

    @property
    def supports_image_urls(self) -> bool:
        return False

    @property
    def has_tool_choice(self) -> bool:
        # deepseek-v4-flash does not always honor a forced tool_choice.
        return not MODEL.startswith("deepseek")
