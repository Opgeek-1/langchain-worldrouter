"""LangChain integration for WorldRouter."""

from importlib import metadata

from langchain_worldrouter.chat_models import ChatWorldRouter

try:
    __version__ = metadata.version(__package__)
except metadata.PackageNotFoundError:
    __version__ = ""

__all__ = ["ChatWorldRouter", "__version__"]
