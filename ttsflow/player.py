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
            "samplerate": engine.sample_rate,
            "channels": engine.channels,
            "dtype": "int16",
        }
        self._volume = config.volume
        # Bound each blocking write so cancellation is checked during a sentence.
        self._write_size = max(1, engine.sample_rate // 50) * engine.channels * engine.sample_width
        sounddevice.check_output_settings(**self._settings)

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
