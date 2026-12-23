"""Load and validate the local TTS configuration."""

from dataclasses import dataclass, field
import math
import os
from pathlib import Path

import yaml


DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.yaml"


def default_models_dir() -> Path:
    cache_home = os.environ.get("XDG_CACHE_HOME")
    cache = Path(cache_home) if cache_home else Path.home() / ".cache"
    if not cache.is_absolute():
        cache = Path.home() / ".cache"
    return cache / "ttsflow" / "models"


@dataclass(frozen=True)
class AudioEffectsConfig:
    enabled: bool = False
    pitch: float = 200
    tempo: float = 0.98
    treble: float = -2
    bass: float = 2
    tremolo_frequency: float = 35
    tremolo_depth: float = 8


@dataclass(frozen=True)
class Config:
    model: str | Path
    noise_scale: float
    noise_w: float
    length_scale: float
    device: int | str | None
    volume: float
    audio_effects: AudioEffectsConfig = AudioEffectsConfig()
    engine_type: str = "piper"
    cache_dir: Path = field(default_factory=default_models_dir)
    show_download_messages: bool = True
    sample_rate: int | None = None


def _section(data, name):
    section = data.get(name, {})
    if not isinstance(section, dict):
        raise ValueError(f"{name} must be a mapping")
    return section


def _number(section, key, default, *, positive=False, minimum=0, maximum=None):
    value = section.get(key, default)
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{key} must be a finite number")
    if positive and value <= 0:
        raise ValueError(f"{key} must be positive")
    if minimum is not None and value < minimum:
        raise ValueError(f"{key} must be at least {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{key} must be at most {maximum}")
    return float(value)


def _load_audio_effects(data):
    effects = _section(data, "audio_effects")
    tremolo = _section(effects, "tremolo")
    # Older custom configuration files without an effects section use raw PCM.
    enabled = effects.get("enabled", "audio_effects" in data)
    if type(enabled) is not bool:
        raise ValueError("audio_effects.enabled must be a boolean")
    return AudioEffectsConfig(
        enabled=enabled,
        pitch=_number(effects, "pitch", 200, minimum=None),
        tempo=_number(effects, "tempo", 0.98, minimum=0.1, maximum=100),
        treble=_number(effects, "treble", -2, minimum=None),
        bass=_number(effects, "bass", 2, minimum=None),
        tremolo_frequency=_number(tremolo, "frequency", 35, positive=True),
        tremolo_depth=_number(tremolo, "depth", 8, maximum=100),
    )


def load_config(path=None, *, model_path: str | Path | None = None):
    path = Path(path).expanduser().resolve() if path is not None else DEFAULT_CONFIG
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("configuration must be a mapping")
        engine = _section(data, "engine")
        voice = _section(data, "voice")
        audio = _section(data, "audio")

        engine_type = engine.get("type", "piper")
        if not isinstance(engine_type, str) or not engine_type.strip():
            raise ValueError("engine.type must be a nonempty string")
        show_download_messages = engine.get("show_download_messages", True)
        if type(show_download_messages) is not bool:
            raise ValueError("engine.show_download_messages must be a boolean")

        model = engine.get("model")
        if model_path is not None:
            model = Path(model_path).expanduser().resolve()
        else:
            if not isinstance(model, str) or not model.strip():
                raise ValueError("engine.model must be a model name or file path")
            model = model.strip()
            # Support existing YAML files that specify a local ONNX path.
            if Path(model).name != model or Path(model).suffix == ".onnx":
                model = (path.parent / Path(model).expanduser()).resolve()

        device = audio.get("device")
        if device is not None and (type(device) not in (int, str)
                                   or (isinstance(device, str) and not device.strip())):
            raise ValueError("audio.device must be null, an index or a device name")
        sample_rate = audio.get("sample_rate")
        if sample_rate is not None and (type(sample_rate) is not int or sample_rate <= 0):
            raise ValueError("audio.sample_rate must be null or a positive integer")
        return Config(
            model=model,
            noise_scale=_number(voice, "noise_scale", 0.667),
            noise_w=_number(voice, "noise_w", 1.0),
            length_scale=_number(voice, "length_scale", 1.0, positive=True),
            device=device,
            volume=_number(audio, "volume", 1.0, maximum=1.0),
            audio_effects=_load_audio_effects(data),
            engine_type=engine_type.strip(),
            show_download_messages=show_download_messages,
            sample_rate=sample_rate,
        )
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise ValueError(f"Invalid TTS configuration {path}: {error}") from error
