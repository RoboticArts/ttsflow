"""Optional, segment-by-segment SoX audio post-processing."""


class AudioEffects:
    def __init__(self, config, sample_rate):
        try:
            import numpy as np
            from sox_effects import apply_effects
        except ImportError as error:
            raise RuntimeError("Audio effects require sox-effects and NumPy") from error

        self._np = np
        self._apply_effects = apply_effects
        self._sample_rate = sample_rate
        self._chain = [
            ["pitch", str(config.pitch)],
            ["tempo", str(config.tempo)],
            ["treble", str(config.treble)],
            ["bass", str(config.bass)],
            ["tremolo", str(config.tremolo_frequency), str(config.tremolo_depth)],
            # Match the automatic rate conversion used by the SoX play command.
            ["rate", "-l", str(sample_rate)],
        ]
        # Version 0.2.0 can construct and validate a chain using empty input.
        try:
            self._apply(np.empty((1, 0), dtype=np.float32))
        except Exception as error:
            raise RuntimeError(
                f"Could not initialize SoX audio effects (requires libsox3): {error}"
            ) from error

    def _apply(self, samples):
        output, rate = self._apply_effects(samples, self._sample_rate, self._chain)
        if rate != self._sample_rate or output.ndim != 2 or output.shape[0] != 1:
            raise RuntimeError("SoX returned an unexpected sample rate or channel count")
        return output

    def process(self, chunks, cancelled):
        """Transform complete PCM segments, checking cancellation between stages."""
        np = self._np
        iterator = iter(chunks)
        while not cancelled():
            try:
                chunk = next(iterator)
            except StopIteration:
                return
            if cancelled():
                return
            if not chunk:
                continue

            samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
            samples *= 1.0 / 32768
            output = self._apply(samples.reshape(1, -1))
            if cancelled():
                return

            # SoX returns float32 samples; convert back to signed 16-bit PCM.
            pcm = np.rint(output * 32768.0)
            np.clip(pcm, -32768, 32767, out=pcm)
            yield pcm.astype(np.int16).tobytes()
