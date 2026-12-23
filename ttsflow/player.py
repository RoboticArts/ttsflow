"""Blocking PCM playback on the manager's worker thread."""

from array import array


class AudioPlayer:
    def __init__(self, config, engine):
        try:
            import sounddevice
        except OSError as error:
            raise RuntimeError("Audio requires PortAudio (install libportaudio2)") from error

        self._sounddevice = sounddevice
        self._settings = {
            "device": config.device,
            "samplerate": config.sample_rate if config.sample_rate is not None else engine.sample_rate,
            "channels": engine.channels,
            "dtype": "int16",
        }
        try:
            sounddevice.check_output_settings(**self._settings)
        except sounddevice.PortAudioError as error:
            if config.sample_rate is not None:
                raise ValueError(
                    f"Unsupported audio.sample_rate {config.sample_rate} Hz for device {config.device!r}: {error}"
                ) from error
            device = sounddevice.query_devices(config.device, kind="output")
            self._settings["samplerate"] = int(device["default_samplerate"])
            sounddevice.check_output_settings(**self._settings)

        self._source_rate = engine.sample_rate
        self._volume = config.volume
        # Bound each blocking write so cancellation is checked during a sentence.
        self._write_size = max(1, self._settings["samplerate"] // 50) * engine.channels * engine.sample_width

    def _resample(self, chunk):
        import numpy as np
        from sox_effects import apply_effects

        samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
        samples *= 1.0 / 32768
        samples = samples.reshape(-1, self._settings["channels"])
        output, rate = apply_effects(
            samples, self._source_rate,
            [["rate", "-l", str(self._settings["samplerate"])]],
            channels_first=False,
        )
        if rate != self._settings["samplerate"]:
            raise RuntimeError("SoX returned an unexpected sample rate")
        pcm = np.rint(output * 32768.0)
        np.clip(pcm, -32768, 32767, out=pcm)
        return pcm.astype(np.int16).tobytes()

    def play(self, chunks, operation):
        stream = self._sounddevice.RawOutputStream(**self._settings)
        try:
            stream.start()
            iterator = iter(chunks)
            while not operation.is_cancellation_requested():
                try:
                    chunk = next(iterator)
                except StopIteration:
                    break
                if operation.is_cancellation_requested():
                    break
                if chunk and self._source_rate != self._settings["samplerate"]:
                    chunk = self._resample(chunk)
                for offset in range(0, len(chunk), self._write_size):
                    if operation.is_cancellation_requested():
                        break
                    block = chunk[offset:offset + self._write_size]
                    if self._volume != 1.0:
                        samples = array("h")
                        samples.frombytes(block)
                        for index, sample in enumerate(samples):
                            samples[index] = int(sample * self._volume)
                        block = samples.tobytes()
                    stream.write(block)

            if operation.is_cancellation_requested():
                stream.abort()
            else:
                # PortAudio stop drains pending samples before returning.
                stream.stop()
        except BaseException:
            stream.abort()
            raise
        finally:
            stream.close()

    def close(self):
        # Each operation owns and closes its stream.
        pass
