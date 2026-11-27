"""WorldRouter chat model for LangChain."""

from __future__ import annotations

from typing import Any

import openai
from langchain_core.language_models.chat_models import LangSmithParams
from langchain_core.utils import from_env, secret_from_env
from langchain_openai.chat_models.base import BaseChatOpenAI
from pydantic import ConfigDict, Field, SecretStr, model_validator
from typing_extensions import Self

DEFAULT_API_BASE = "https://inference-api.worldrouter.ai/v1"
ATTRIBUTION_HEADERS = {"X-Title": "LangChain"}


class ChatWorldRouter(BaseChatOpenAI):
    """WorldRouter chat model.

    WorldRouter is an OpenAI-compatible API gateway that serves GPT, Claude,
    Gemini, DeepSeek, and GLM models with one API key. Model ids are listed at
    https://www.worldrouter.ai/models.

    Setup:
        Install ``langchain-worldrouter`` and set ``WORLDROUTER_API_KEY``.

        .. code-block:: bash

            pip install -U langchain-worldrouter
            export WORLDROUTER_API_KEY="your-api-key"

    Key init args:
        model: str
            WorldRouter model id, for example ``deepseek-v4-flash``,
            ``gemini-4-neon`` or ``claude-sonnet-5-5``.
        temperature: Optional[float]
            Sampling temperature.
        max_tokens: Optional[int]
            Maximum number of tokens to generate.
        api_key: Optional[str]
            WorldRouter API key. Read from ``WORLDROUTER_API_KEY`` if not passed.
        base_url: Optional[str]
            API base URL. Read from ``WORLDROUTER_API_BASE`` if not passed,
            defaults to ``https://inference-api.worldrouter.ai/v1``.

    Instantiate:
        .. code-block:: python

            from langchain_worldrouter import ChatWorldRouter

            llm = ChatWorldRouter(model="deepseek-v4-flash", temperature=0)

    Invoke:
        .. code-block:: python

            llm.invoke("Write a haiku about routers.")

    Tool calling:
        .. code-block:: python

            from pydantic import BaseModel, Field


            class GetWeather(BaseModel):
                '''Get the current weather in a given location.'''

                location: str = Field(..., description="City name")


            llm.bind_tools([GetWeather]).invoke("What's the weather in Paris?")

    Structured output:
        .. code-block:: python

            class Joke(BaseModel):
                setup: str
                punchline: str


            llm.with_structured_output(Joke).invoke("Tell me a joke about cats")
    """

    model_name: str = Field(alias="model")
    """WorldRouter model id."""

    api_key: SecretStr | None = Field(
        default_factory=secret_from_env("WORLDROUTER_API_KEY", default=None),
    )
    """WorldRouter API key. Read from ``WORLDROUTER_API_KEY`` if not provided."""

    api_base: str = Field(
        alias="base_url",
        default_factory=from_env("WORLDROUTER_API_BASE", default=DEFAULT_API_BASE),
    )
    """API base URL. Read from ``WORLDROUTER_API_BASE`` if not provided."""

    model_config = ConfigDict(populate_by_name=True)

    @property
    def _llm_type(self) -> str:
        return "chat-worldrouter"

    @property
    def lc_secrets(self) -> dict[str, str]:
        return {
            "api_key": "WORLDROUTER_API_KEY",
            "openai_api_key": "WORLDROUTER_API_KEY",
        }

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        return ["langchain_worldrouter", "chat_models"]

    @classmethod
    def is_lc_serializable(cls) -> bool:
        # langchain-core only deserializes allowlisted partner packages.
        return False

    def _get_ls_params(
        self, stop: list[str] | None = None, **kwargs: Any
    ) -> LangSmithParams:
        ls_params = super()._get_ls_params(stop=stop, **kwargs)
        ls_params["ls_provider"] = "worldrouter"
        return ls_params

    @model_validator(mode="after")
    def validate_environment(self) -> Self:
        """Build OpenAI clients that point at WorldRouter.

        Replaces ``BaseChatOpenAI.validate_environment`` so that an
        ``OPENAI_API_KEY`` in the environment is never sent to WorldRouter.
        """
        if self.n is not None and self.n < 1:
            raise ValueError("n must be at least 1.")
        if self.n is not None and self.n > 1 and self.streaming:
            raise ValueError("n must be 1 when streaming.")
        if not (self.api_key and self.api_key.get_secret_value()):
            raise ValueError(
                "WorldRouter API key not found. Set WORLDROUTER_API_KEY or pass "
                "api_key=..."
            )
        headers = {**ATTRIBUTION_HEADERS, **(self.default_headers or {})}
        client_params: dict = {
            k: v
            for k, v in {
                "api_key": self.api_key.get_secret_value(),
                "base_url": self.api_base,
                "timeout": self.request_timeout,
                "max_retries": self.max_retries,
                "default_headers": headers,
                "default_query": self.default_query,
            }.items()
            if v is not None
        }
        if not self.client:
            self.root_client = openai.OpenAI(
                **client_params, http_client=self.http_client
            )
            self.client = self.root_client.chat.completions
        if not self.async_client:
            self.root_async_client = openai.AsyncOpenAI(
                **client_params, http_client=self.http_async_client
            )
            self.async_client = self.root_async_client.chat.completions
        return self
