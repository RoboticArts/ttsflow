"""Speech synthesis engines and their model preparation."""

from pathlib import Path


def create_engine(config):
    if config.engine_type == "piper":
        return PiperEngine(config)
    raise ValueError(f"Unsupported TTS engine: {config.engine_type}")


class PiperEngine:
    def __init__(self, config):
        from piper_tts import PiperVoice, SynthesisConfig

        self._voice = PiperVoice.load(self._ensure_model(config))
        self.sample_rate = self._voice.config.sample_rate
        self.channels = 1
        self.sample_width = 2
        self._synthesis_config = SynthesisConfig(
            noise_scale=config.noise_scale,
            noise_w_scale=config.noise_w,
            length_scale=config.length_scale,
        )

    def _ensure_model(self, config) -> Path:
        downloaded = False
        if isinstance(config.model, Path):
            model = config.model
        else:
            directory = config.cache_dir / "piper"
            model = directory / f"{config.model}.onnx"
            if self._missing_files(model):
                from piper_tts.download_voices import download_voice

                if config.show_download_messages:
                    print(f"Model '{config.model}' not found locally. Downloading...", flush=True)
                try:
                    directory.mkdir(parents=True, exist_ok=True)
                    voice_name = download_voice(config.model, directory)
                except Exception as error:
                    raise RuntimeError(
                        f"Could not download Piper voice {config.model} to {directory}: {error}"
                    ) from error
                model = directory / f"{voice_name}.onnx"
                downloaded = True

        missing = self._missing_files(model)
        if missing:
            raise ValueError("Missing or empty Piper model files: " + ", ".join(missing))
        if downloaded and config.show_download_messages:
            print("Model downloaded successfully.", flush=True)
        return model

    @staticmethod
    def _missing_files(model: Path) -> list[str]:
        return [
            str(file)
            for file in (model, Path(f"{model}.json"))
            if not file.is_file() or file.stat().st_size == 0
        ]

    def synthesize(self, text):
        for chunk in self._voice.synthesize(text, syn_config=self._synthesis_config):
            yield chunk.audio_int16_bytes

    def close(self):
        self._voice = None
