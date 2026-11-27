# langchain-worldrouter

LangChain integration for [WorldRouter](https://www.worldrouter.ai), an OpenAI-compatible API gateway that serves GPT, Claude, Gemini, DeepSeek and GLM models through one API key.

## Installation

```bash
pip install -U langchain-worldrouter
```

Get an API key at [worldrouter.ai](https://www.worldrouter.ai) and set it:

```bash
export WORLDROUTER_API_KEY="your-api-key"
```

## Chat models

```python
from langchain_worldrouter import ChatWorldRouter

llm = ChatWorldRouter(model="deepseek-v4-flash")
llm.invoke("Write a haiku about routers.")
```

Any model id from the [model list](https://www.worldrouter.ai/models) works, for example `deepseek-v4-flash`, `gemini-4-neon` or `claude-sonnet-5-5`.

`ChatWorldRouter` supports streaming, async, tool calling, structured output and (on image-capable models such as `gemini-4-neon`) image input:

```python
from pydantic import BaseModel


class City(BaseModel):
    name: str
    country: str


llm.with_structured_output(City).invoke("Paris is the capital of which country?")
```

### Configuration

| Argument | Environment variable | Default |
|---|---|---|
| `api_key` | `WORLDROUTER_API_KEY` | required |
| `base_url` | `WORLDROUTER_API_BASE` | `https://inference-api.worldrouter.ai/v1` |

`ChatWorldRouter` never falls back to `OPENAI_API_KEY`, so an OpenAI key in your environment is not sent to WorldRouter.

Requests carry an `X-Title: LangChain` header so WorldRouter can see traffic from this integration. Pass `default_headers={"X-Title": "YourApp"}` to override it.

## Development

```bash
uv sync --group test
uv run pytest tests/unit_tests
WORLDROUTER_API_KEY=... uv run pytest tests/integration_tests
```

## License

MIT
