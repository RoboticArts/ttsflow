from pathlib import Path
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from ttsflow.config import AudioEffectsConfig, load_config
from ttsflow.effects import AudioEffects


_RATE = 22050
_CHAIN = [
    ["pitch", "200"],
    ["tempo", "0.98"],
    ["treble", "-2"],
    ["bass", "2"],
    ["tremolo", "35", "8"],
    ["rate", "-l", "22050"],
]


class EffectsConfigTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "voice.onnx").touch()
        (self.root / "voice.onnx.json").touch()
        self.config = self.root / "config.yaml"

    def load(self, settings=""):
        self.config.write_text("engine: {model: voice.onnx}\n" + settings)
        return load_config(self.config)

    def test_reference_defaults(self):
        config = self.load("audio_effects: {}\n")
        self.assertEqual(config.length_scale, 1.0)
        self.assertEqual(config.audio_effects, AudioEffectsConfig(enabled=True))

    def test_project_configuration(self):
        config = load_config()
        self.assertEqual(config.engine_type, "piper")
        self.assertEqual(config.model, "en_US-ryan-medium")
        self.assertEqual((config.noise_scale, config.noise_w, config.length_scale), (0.667, 1.0, 1.25))
        self.assertEqual(config.audio_effects, AudioEffectsConfig(enabled=True))

    def test_disabled_and_legacy_config(self):
        self.assertFalse(self.load("audio_effects: {enabled: false}\n").audio_effects.enabled)
        self.assertFalse(self.load().audio_effects.enabled)

    def test_custom_values(self):
        config = self.load(
            "audio_effects:\n"
            "  enabled: true\n"
            "  pitch: -100\n"
            "  tempo: 1.2\n"
            "  treble: 3\n"
            "  bass: -4\n"
            "  tremolo: {frequency: 7, depth: 12}\n"
        )
        self.assertEqual(
            config.audio_effects,
            AudioEffectsConfig(True, -100, 1.2, 3, -4, 7, 12),
        )

    def test_invalid_values(self):
        for settings, name in (
            ("enabled: yes-please", "enabled"),
            ("tempo: 0", "tempo"),
            ("pitch: .nan", "pitch"),
            ("tremolo: {frequency: 0}", "frequency"),
            ("tremolo: {depth: 101}", "depth"),
        ):
            with self.subTest(settings=settings):
                with self.assertRaisesRegex(ValueError, name):
                    self.load("audio_effects: {" + settings + "}\n")


class AudioEffectsTests(unittest.TestCase):
    def setUp(self):
        self.apply = Mock(side_effect=lambda array, rate, chain: (array, rate))
        self.module = SimpleNamespace(apply_effects=self.apply)
        with patch.dict("sys.modules", {"sox_effects": self.module}):
            self.effects = AudioEffects(AudioEffectsConfig(enabled=True), _RATE)

    def test_reference_order_and_rate(self):
        empty, rate, chain = self.apply.call_args.args
        self.assertEqual(empty.shape, (1, 0))
        self.assertEqual(empty.dtype, np.float32)
        self.assertEqual(rate, _RATE)
        self.assertEqual(chain, _CHAIN)

    def test_pcm_conversion_and_incremental_processing(self):
        original = np.array([-32768, 0, 32767], dtype=np.int16).tobytes()
        next_segment = Mock()

        def segments():
            yield original
            next_segment()
            yield original

        processed = self.effects.process(segments(), lambda: False)
        self.assertEqual(next(processed), original)
        next_segment.assert_not_called()
        samples, rate, chain = self.apply.call_args.args
        self.assertEqual(samples.shape, (1, 3))
        self.assertEqual(samples.dtype, np.float32)
        np.testing.assert_array_equal(samples[0], [-1, 0, 32767 / 32768])
        self.assertEqual(rate, _RATE)
        self.assertEqual(chain, _CHAIN)
        self.assertEqual(list(processed), [original])
        next_segment.assert_called_once()

    def test_pcm_clipping(self):
        self.apply.side_effect = lambda samples, rate, chain: (
            np.array([[-1.2, -0.5, 0.5, 1.2]], dtype=np.float32), rate
        )
        output = next(self.effects.process(iter([bytes(8)]), lambda: False))
        np.testing.assert_array_equal(
            np.frombuffer(output, dtype=np.int16), [-32768, -16384, 16384, 32767]
        )

    def test_cancel_during_synthesis_skips_processing(self):
        cancelled = Event()
        self.apply.reset_mock()

        def segments():
            cancelled.set()
            yield bytes(4)

        self.assertEqual(list(self.effects.process(segments(), cancelled.is_set)), [])
        self.apply.assert_not_called()

    def test_cancel_during_processing_discards_output(self):
        cancelled = Event()
        next_segment = Mock()

        def apply(samples, rate, chain):
            cancelled.set()
            return samples, rate

        def segments():
            yield bytes(4)
            next_segment()
            yield bytes(4)

        self.apply.side_effect = apply
        self.assertEqual(list(self.effects.process(segments(), cancelled.is_set)), [])
        next_segment.assert_not_called()

    def test_rejects_changed_sample_rate(self):
        self.apply.side_effect = lambda samples, rate, chain: (samples, rate + 1)
        with self.assertRaisesRegex(RuntimeError, "sample rate"):
            list(self.effects.process(iter([bytes(4)]), lambda: False))

    def test_invalid_native_chain_fails_initialization(self):
        self.apply.side_effect = RuntimeError("invalid options")
        with patch.dict("sys.modules", {"sox_effects": self.module}):
            with self.assertRaisesRegex(RuntimeError, "invalid options"):
                AudioEffects(AudioEffectsConfig(enabled=True), _RATE)


class NativeEffectsTests(unittest.TestCase):
    def test_real_sox_package(self):
        # The integration test uses the installed library, with no voice or speaker.
        try:
            from sox_effects import apply_effects, effect_names
            effect_names()
        except (ImportError, RuntimeError) as error:
            self.skipTest(f"Native SoX library unavailable: {error}")

        processor = AudioEffects(AudioEffectsConfig(enabled=True), _RATE)
        tone = (8192 * np.sin(2 * np.pi * 440 * np.arange(_RATE) / _RATE)).astype(np.int16)
        actual = np.frombuffer(
            next(processor.process(iter([tone.tobytes()]), lambda: False)), dtype=np.int16
        )

        expected, rate = apply_effects(
            tone.astype(np.float32).reshape(1, -1) / 32768, _RATE, _CHAIN
        )
        self.assertEqual(rate, _RATE)
        expected = np.clip(np.rint(expected * 32768), -32768, 32767).astype(np.int16)
        np.testing.assert_array_equal(actual, expected.ravel())
        self.assertAlmostEqual(len(actual) / len(tone), 1 / 0.98, places=3)


if __name__ == "__main__":
    unittest.main()
