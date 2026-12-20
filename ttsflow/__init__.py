"""Text-to-speech execution, effects and playback."""

from pathlib import Path

from .manager import TTSManager
from .operator import Operator

__all__ = ["initialize", "speak", "close", "Operator"]

_manager = TTSManager()


def initialize(
    config_path: str | Path | None = None, *, model_path: str | Path | None = None
) -> None:
    _manager.initialize(config_path, model_path=model_path)


def speak(text: str) -> Operator[bool]:
    return _manager.speak(text)


def close() -> None:
    _manager.close()
