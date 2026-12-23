from array import array
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
import sys
import tempfile
from threading import Barrier, Event, Thread
import unittest
from unittest.mock import Mock, call, patch

import ttsflow as tts
from ttsflow.config import AudioEffectsConfig, Config, load_config
from ttsflow.engine import PiperEngine, create_engine
from ttsflow.manager import TTSManager
from ttsflow.operator import Operator
from ttsflow.player import AudioPlayer


class ManagerTests(unittest.TestCase):
    def setUp(self):
        self.manager = TTSManager()
        self.engine = Mock()
        self.engine.synthesize.side_effect = lambda text: iter([text])
        self.player = Mock()
        self.order = []
        self.entered = Event()
        self.release = Event()

        def play(chunks, operation):
            text = next(chunks)
            self.order.append(text)
            if text == "hold":
                self.entered.set()
                if not self.release.wait(5):
                    raise TimeoutError("Test did not release playback")

        self.player.play.side_effect = play
        self.config = Mock(audio_effects=AudioEffectsConfig())
        self.config_loader = self.start_patch("load_config", return_value=self.config)
        self.engine_factory = self.start_patch("create_engine", return_value=self.engine)
        self.start_patch("AudioPlayer", return_value=self.player)
        self.addCleanup(self.manager.close)
        self.addCleanup(self.release.set)

    def start_patch(self, name, **kwargs):
        patcher = patch("ttsflow.manager." + name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def initialize(self):
        self.manager.initialize()

    def hold(self):
        op = self.manager.speak("hold")
        self.assertTrue(self.entered.wait(2))
        return op

    def assert_result(self, operation, expected):
        self.assertIsNone(operation.wait_for_completion(2))
        result = operation.result()
        self.assertIs(result, expected)
        return result

    def test_lifecycle_and_repeated_initialize(self):
        self.initialize()
        self.initialize()
        self.engine_factory.assert_called_once()
        with self.assertRaises(RuntimeError):
            self.manager.initialize("another.yaml")
        self.manager.close()
        self.manager.close()
        self.engine.close.assert_called_once()
        self.player.close.assert_called_once()
        self.initialize()
        self.assertEqual(self.engine_factory.call_count, 2)

    def test_before_initialize_and_invalid_text(self):
        with self.assertRaisesRegex(RuntimeError, "initialize"):
            self.manager.speak("hello")
        self.initialize()
        with self.assertRaises(TypeError):
            self.manager.speak(None)
        with self.assertRaises(ValueError):
            self.manager.speak("  ")

    def test_fifo_nonblocking_and_no_overlap(self):
        self.initialize()
        first = self.hold()
        second = self.manager.speak("second")
        third = self.manager.speak("third")
        self.assertIsNone(second.result())
        self.assertEqual(self.order, ["hold"])
        self.assertIsNone(first.result())
        self.release.set()
        self.assert_result(third, True)
        self.assert_result(first, True)
        self.assert_result(second, True)
        self.assertEqual(self.order, ["hold", "second", "third"])

    def test_timeout_and_callbacks(self):
        self.initialize()
        op = self.hold()
        received = Event()
        callback = Mock(side_effect=lambda result: received.set())
        op.on_result(callback)
        self.assertIsNone(op.result())
        with self.assertRaises(TimeoutError):
            op.wait_for_completion(0)
        self.assertIsNone(op.result())
        self.release.set()
        result = self.assert_result(op, True)
        self.assertTrue(received.wait(2))
        callback.assert_called_once_with(result)
        self.assertIs(callback.call_args.args[0], result)
        late = Mock()
        op.on_result(late)
        late.assert_called_once_with(result)
        self.assertIs(late.call_args.args[0], result)

    def test_pending_cancel(self):
        self.initialize()
        self.hold()
        op = self.manager.speak("skip")
        notified = Event()
        callback = Mock(side_effect=lambda result: notified.set())
        op.on_result(callback)
        self.assertIsNone(op.cancel())
        op.cancel()
        result = self.assert_result(op, False)
        self.assertTrue(notified.wait(2))
        callback.assert_called_once()
        self.assertIs(callback.call_args.args[0], result)
        late = Mock()
        op.on_result(late)
        self.assertIs(late.call_args.args[0], result)
        after = self.manager.speak("after")
        self.release.set()
        self.assert_result(after, True)
        self.assertEqual(self.order, ["hold", "after"])

    def test_pending_cancel_does_not_wait_for_result_callbacks(self):
        self.initialize()
        self.hold()
        op = self.manager.speak("skip")
        entered = Event()
        release = Event()
        notified = Event()
        cancel_returned = Event()
        results = []

        def callback(result):
            results.append(result)
            entered.set()
            release.wait(5)
            notified.set()

        def cancel():
            op.cancel()
            cancel_returned.set()

        op.on_result(callback)
        cancelling = Thread(target=cancel)
        cancelling.start()
        try:
            self.assertTrue(entered.wait(2))
            self.assertTrue(cancel_returned.wait(2))
            self.assert_result(op, False)
            op.cancel()
            self.assertFalse(notified.is_set())
            after = self.manager.speak("after")
            self.release.set()
            self.assert_result(after, True)
            self.assertEqual(self.order, ["hold", "after"])
        finally:
            release.set()
            cancelling.join(2)
        self.assertTrue(notified.wait(2))
        self.assertEqual(len(results), 1)
        self.assertIs(results[0], op.result())

    def test_running_cancel(self):
        self.initialize()
        op = self.hold()
        notified = Event()
        callback = Mock(side_effect=lambda result: notified.set())
        op.on_result(callback)
        self.assertIsNone(op.cancel())
        op.cancel()
        self.assertIsNone(op.result())
        with self.assertRaises(TimeoutError):
            op.wait_for_completion(0)
        self.release.set()
        result = self.assert_result(op, False)
        self.assertTrue(notified.wait(2))
        callback.assert_called_once()
        self.assertIs(callback.call_args.args[0], result)

    def test_engine_failure_and_worker_survival(self):
        self.initialize()
        error = RuntimeError("synthesis failed")
        self.engine.synthesize.side_effect = [error, iter(["after"])]
        notified = Event()
        callback = Mock(side_effect=lambda result: notified.set())
        with self.assertLogs("ttsflow.manager", level="ERROR") as logs:
            op = self.manager.speak("fail")
            op.on_result(callback)
            result = self.assert_result(op, False)
        self.assertIn("synthesis failed", "\n".join(logs.output))
        self.assertTrue(notified.wait(2))
        callback.assert_called_once()
        self.assertIs(callback.call_args.args[0], result)
        self.assert_result(self.manager.speak("after"), True)

    def test_audio_failure_and_worker_survival(self):
        self.initialize()
        error = RuntimeError("audio failed")
        self.player.play.side_effect = [error, None]
        with self.assertLogs("ttsflow.manager", level="ERROR") as logs:
            self.assert_result(self.manager.speak("fail"), False)
        self.assertIn("audio failed", "\n".join(logs.output))
        self.assert_result(self.manager.speak("after"), True)

    def test_close_cancels_running_and_pending(self):
        self.initialize()
        running = self.hold()
        pending = self.manager.speak("pending")
        closing = Thread(target=self.manager.close)
        closing.start()
        try:
            self.assert_result(pending, False)
            self.assertTrue(running.is_cancellation_requested())
            with self.assertRaises(RuntimeError):
                self.manager.speak("rejected")
        finally:
            self.release.set()
            closing.join(2)
        self.assertFalse(closing.is_alive())
        self.assert_result(running, False)
        self.assertEqual(self.order, ["hold"])

    def test_feedback_includes_queue_time(self):
        self.initialize()
        self.hold()
        pending = self.manager.speak("queued")
        received = Event()
        payloads = []

        def feedback(payload):
            payloads.append(payload)
            received.set()

        pending.on_feedback(feedback)
        self.assertTrue(received.wait(2))
        self.assertIsNone(pending.result())
        self.assertGreaterEqual(payloads[0]["elapsed_time"], 0.5)
        self.release.set()
        self.assert_result(pending, True)

    def test_public_api(self):
        self.assertNotIn("OperationState", tts.__all__)
        self.assertNotIn("Result", tts.__all__)
        self.assertNotIn("OperationResult", tts.__all__)
        with patch.object(tts, "_manager", self.manager):
            tts.initialize()
            self.assert_result(tts.speak("Hello"), True)
            tts.close()

    def test_initialization_failure_can_be_retried(self):
        with patch("ttsflow.manager.AudioPlayer", side_effect=RuntimeError("audio")):
            with self.assertRaisesRegex(RuntimeError, "audio"):
                self.initialize()
        self.engine.close.assert_called_once()
        self.initialize()
        self.assert_result(self.manager.speak("retry"), True)

    def test_disabled_effects_bypass_processor(self):
        factory = self.start_patch("AudioEffects")
        self.initialize()
        self.assert_result(self.manager.speak("raw"), True)
        factory.assert_not_called()
        self.assertEqual(self.order, ["raw"])

    def test_enabled_effects_transform_pcm_before_playback(self):
        self.config.audio_effects = AudioEffectsConfig(enabled=True)
        effects = Mock()
        effects.process.side_effect = lambda chunks, cancelled: (
            chunk.upper() for chunk in chunks
        )
        factory = self.start_patch("AudioEffects", return_value=effects)
        self.initialize()
        self.assert_result(self.manager.speak("processed"), True)
        factory.assert_called_once_with(self.config.audio_effects, self.engine.sample_rate)
        self.assertEqual(self.order, ["PROCESSED"])

    def test_effects_failure_and_worker_survival(self):
        self.config.audio_effects = AudioEffectsConfig(enabled=True)
        error = RuntimeError("effects failed")
        effects = Mock()
        effects.process.side_effect = [error, iter(["after"])]
        self.start_patch("AudioEffects", return_value=effects)
        self.initialize()
        with self.assertLogs("ttsflow.manager", level="ERROR") as logs:
            self.assert_result(self.manager.speak("fail"), False)
        self.assertIn("effects failed", "\n".join(logs.output))
        self.assert_result(self.manager.speak("after"), True)


class OperatorTests(unittest.TestCase):
    def test_wait_and_result_are_independent(self):
        op = Operator[dict[str, int]]()
        self.assertIsNone(op.result())
        with self.assertRaises(TimeoutError):
            op.wait_for_completion(0)
        stored = {"value": 42}
        op._set_result(stored)
        self.assertIsNone(op.wait_for_completion(0))
        self.assertIs(op.result(), stored)
        op._set_result({"value": 0})
        self.assertIsNone(op.cancel())
        self.assertFalse(op.is_cancellation_requested())
        self.assertIs(op.result(), stored)

    def test_executor_decides_result_after_cancellation(self):
        executor = Mock()
        op = Operator[str](cancel_callback=executor)
        callback = Mock()
        op.on_result(callback)
        self.assertIsNone(op.cancel())
        op.cancel()
        executor.assert_called_once_with(op)
        self.assertTrue(op.is_cancellation_requested())
        self.assertIsNone(op.result())
        callback.assert_not_called()
        with self.assertRaises(TimeoutError):
            op.wait_for_completion(0)
        op._set_result("Executor result")
        self.assertIsNone(op.wait_for_completion(0))
        self.assertEqual(op.result(), "Executor result")
        callback.assert_called_once_with("Executor result")
        op.cancel()
        executor.assert_called_once()

    def test_none_is_an_allowed_executor_result(self):
        op = Operator[None]()
        callback = Mock()
        op.on_result(callback)
        op._set_result(None)
        self.assertIsNone(op.wait_for_completion(0))
        self.assertIsNone(op.result())
        callback.assert_called_once_with(None)
        late = Mock()
        op.on_result(late)
        late.assert_called_once_with(None)

    def test_concurrent_cancel_notifies_once(self):
        executor = Mock(side_effect=lambda operation: operation._set_result("stopped", notify_async=True))
        op = Operator[str](cancel_callback=executor)
        notified = Event()
        callback = Mock(side_effect=lambda result: notified.set())
        op.on_result(callback)
        barrier = Barrier(4)

        def cancel():
            barrier.wait(timeout=2)
            op.cancel()

        callers = [Thread(target=cancel) for _ in range(3)]
        for caller in callers:
            caller.start()
        barrier.wait(timeout=2)
        for caller in callers:
            caller.join(2)
            self.assertFalse(caller.is_alive())
        self.assertTrue(notified.wait(2))
        self.assertIsNone(op.wait_for_completion(0))
        self.assertEqual(op.result(), "stopped")
        executor.assert_called_once_with(op)
        callback.assert_called_once()
        self.assertIs(callback.call_args.args[0], op.result())

    def test_default_feedback_is_lazy_and_single(self):
        op = Operator()
        self.addCleanup(op._set_result, "done")
        self.assertIsNone(op._feedback_thread)
        received = Event()
        callback = Mock(side_effect=lambda payload: received.set())
        op.on_feedback(callback)
        worker = op._feedback_thread
        op.on_feedback(Mock())
        self.assertIs(op._feedback_thread, worker)
        self.assertTrue(received.wait(2))
        op._set_result("done")
        worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(op.result(), "done")

    def test_custom_feedback(self):
        op = Operator(default_feedback=False)
        callback = Mock()
        op.on_feedback(callback)
        self.assertIsNone(op._feedback_thread)
        op.emit_feedback({"custom": 1})
        callback.assert_called_once_with({"custom": 1})
        op._set_result(False)
        op.emit_feedback({"custom": 2})
        self.assertEqual(callback.call_count, 1)

    def test_feedback_time_starts_at_creation(self):
        clock = Mock()
        clock.monotonic.side_effect = [100.0, 103.5]
        received = Event()
        feedback = Mock(side_effect=lambda payload: received.set())
        with patch("ttsflow.operator.time", clock):
            op = Operator()
            try:
                op.on_feedback(feedback)
                self.assertTrue(received.wait(2))
                feedback.assert_called_once_with({"elapsed_time": 3.5})
            finally:
                op._set_result(True)
                op._feedback_thread.join(2)

    def test_feedback_registration_after_completion(self):
        op = Operator()
        op._set_result(False)
        callback = Mock()
        op.on_feedback(callback)
        self.assertIsNone(op._feedback_thread)
        callback.assert_not_called()

    def test_result_after_inflight_feedback(self):
        op = Operator()
        entered = Event()
        release = Event()
        notified = Event()
        events = []

        def feedback(payload):
            entered.set()
            release.wait(5)
            events.append("feedback")

        def result_callback(result):
            events.append("result")
            notified.set()

        op.on_feedback(feedback)
        op.on_result(result_callback)
        try:
            self.assertTrue(entered.wait(2))
            op._set_result(False)
            self.assertIsNone(op.wait_for_completion(0))
            self.assertIs(op.result(), False)
            self.assertFalse(notified.is_set())
        finally:
            release.set()
        self.assertTrue(notified.wait(2))
        op._feedback_thread.join(2)
        self.assertEqual(events, ["feedback", "result"])

    def test_callback_can_cancel_its_own_operation(self):
        op = Operator[str](cancel_callback=lambda operation: operation._set_result("cancelled"))
        notified = Event()
        op.on_feedback(lambda payload: op.cancel())
        op.on_result(lambda result: notified.set())
        self.assertTrue(notified.wait(2))
        self.assertEqual(op.result(), "cancelled")

    def test_callback_exceptions_are_isolated(self):
        op = Operator(default_feedback=False)
        op.on_feedback(Mock(side_effect=RuntimeError("callback failed")))
        feedback = Mock()
        op.on_feedback(feedback)
        op.on_result(Mock(side_effect=RuntimeError("callback failed")))
        notified = Event()
        result = Mock(side_effect=lambda value: notified.set())
        op.on_result(result)
        with self.assertLogs("ttsflow.operator", level="ERROR"):
            op.emit_feedback({"elapsed_time": 1.0})
            op._set_result(False)
            self.assertTrue(notified.wait(2))
        feedback.assert_called_once()
        result.assert_called_once()
        self.assertIs(op.result(), False)


class ConfigTests(unittest.TestCase):
    def test_relative_model_and_parameters(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "voice.onnx").touch()
            (root / "voice.onnx.json").touch()
            config = root / "configuration.yaml"
            config.write_text("engine:\n  model: voice.onnx\naudio:\n  volume: 0.5\n")
            loaded = load_config(config)
            self.assertEqual(loaded.model, root / "voice.onnx")
            self.assertEqual(loaded.volume, 0.5)
            self.assertEqual(loaded.length_scale, 1.0)
            self.assertIsNone(loaded.sample_rate)
            config.write_text("engine:\n  model: voice.onnx\naudio:\n  volume: 2\n")
            with self.assertRaisesRegex(ValueError, "volume"):
                load_config(config)

    def test_missing_model(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "configuration.yaml"
            config.write_text("engine:\n  model: voice.onnx\n")
            with self.assertRaisesRegex(ValueError, "voice.onnx.json"):
                create_engine(load_config(config))

    def test_explicit_model_with_packaged_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "voice.onnx"
            config = load_config(model_path=path)
            self.assertEqual(config.model, path)
            self.assertEqual(config.length_scale, 1.25)
            self.assertTrue(config.audio_effects.enabled)
            self.assertIsNone(config.sample_rate)

    def test_playback_sample_rate_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            for value, expected in (("null", None), ("48000", 48000)):
                with self.subTest(value=value):
                    path.write_text(f"engine: {{model: voice}}\naudio: {{sample_rate: {value}}}\n")
                    self.assertEqual(load_config(path).sample_rate, expected)
            for value in ("0", "-1", "true", "44100.5", "'48000'"):
                with self.subTest(value=value):
                    path.write_text(f"engine: {{model: voice}}\naudio: {{sample_rate: {value}}}\n")
                    with self.assertRaisesRegex(ValueError, "audio.sample_rate"):
                        load_config(path)

    def test_cache_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict("os.environ", {"XDG_CACHE_HOME": directory}):
                config = load_config()
            self.assertEqual(config.cache_dir, Path(directory) / "ttsflow" / "models")

    def test_download_messages_configuration(self):
        self.assertTrue(load_config().show_download_messages)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text("engine: {model: voice, show_download_messages: false}\n")
            self.assertFalse(load_config(path).show_download_messages)
            path.write_text("engine: {model: voice, show_download_messages: invalid}\n")
            with self.assertRaisesRegex(ValueError, "show_download_messages"):
                load_config(path)

    def test_unsupported_engine(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text("engine: {type: unknown, model: voice}\n")
            with self.assertRaisesRegex(ValueError, "Unsupported TTS engine"):
                create_engine(load_config(path))


class ModelTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.config = Config(
            "en_US-ryan-medium", 0.667, 1.0, 1.25, None, 1.0,
            cache_dir=self.root,
        )
        self.model = self.root / "piper" / "en_US-ryan-medium.onnx"

        def download(name, directory):
            self.assertEqual(name, self.config.model)
            self.assertEqual(directory, self.model.parent)
            self.model.write_bytes(b"model")
            Path(f"{self.model}.json").write_text("{}")
            return name

        self.download = Mock(side_effect=download)
        patcher = patch("piper_tts.download_voices.download_voice", self.download)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_download_and_reuse(self):
        self.config = replace(self.config, model="en_US-example-medium")
        self.model = self.model.parent / f"{self.config.model}.onnx"
        engine = PiperEngine.__new__(PiperEngine)
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(engine._ensure_model(self.config), self.model)
        self.assertEqual(output.getvalue().splitlines(), [
            f"Model '{self.config.model}' not found locally. Downloading...",
            "Model downloaded successfully.",
        ])
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(engine._ensure_model(self.config), self.model)
        self.assertEqual(output.getvalue(), "")
        self.download.assert_called_once_with(self.config.model, self.model.parent)

    def test_incomplete_download_does_not_print_success(self):
        engine = PiperEngine.__new__(PiperEngine)
        self.download.side_effect = lambda name, directory: name
        with redirect_stdout(StringIO()) as output:
            with self.assertRaisesRegex(ValueError, "Missing or empty"):
                engine._ensure_model(self.config)
        self.assertEqual(output.getvalue().splitlines(), [
            f"Model '{self.config.model}' not found locally. Downloading...",
        ])

    def test_download_messages_can_be_disabled(self):
        config = replace(self.config, show_download_messages=False)
        engine = PiperEngine.__new__(PiperEngine)
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(engine._ensure_model(config), self.model)
        self.assertEqual(output.getvalue(), "")
        self.download.assert_called_once_with(config.model, self.model.parent)

    def test_missing_companion_is_downloaded(self):
        self.model.parent.mkdir()
        self.model.write_bytes(b"model")
        engine = PiperEngine.__new__(PiperEngine)
        self.assertEqual(engine._ensure_model(self.config), self.model)
        self.download.assert_called_once()

    def test_download_failure_can_be_retried(self):
        engine = PiperEngine.__new__(PiperEngine)
        download = self.download.side_effect
        self.download.side_effect = OSError("offline")
        with self.assertRaisesRegex(RuntimeError, "offline"):
            engine._ensure_model(self.config)
        self.download.side_effect = download
        self.assertEqual(engine._ensure_model(self.config), self.model)

    def test_explicit_path_does_not_download(self):
        engine = PiperEngine.__new__(PiperEngine)
        path = self.root / "local.onnx"
        config = load_config(model_path=path)
        with self.assertRaisesRegex(ValueError, "local.onnx"):
            engine._ensure_model(config)
        path.write_bytes(b"model")
        Path(f"{path}.json").write_text("{}")
        self.assertEqual(engine._ensure_model(config), path)
        self.download.assert_not_called()


class AudioTests(unittest.TestCase):
    def setUp(self):
        self.config = Config(Path("voice.onnx"), 0.667, 1.0, 1.15, None, 0.5)
        self.engine = Mock(sample_rate=1000, channels=1, sample_width=2)
        self.sounddevice = Mock(PortAudioError=RuntimeError)
        self.stream = self.sounddevice.RawOutputStream.return_value
        with patch.dict(sys.modules, {"sounddevice": self.sounddevice}):
            self.player = AudioPlayer(self.config, self.engine)

    def test_native_sample_rate(self):
        settings = dict(device=None, samplerate=1000, channels=1, dtype="int16")
        self.sounddevice.check_output_settings.assert_called_once_with(**settings)
        self.sounddevice.query_devices.assert_not_called()
        with patch.object(self.player, "_resample") as resample:
            self.player.play(iter([bytes(2)]), Operator())
            resample.assert_not_called()
        self.sounddevice.RawOutputStream.assert_called_once_with(**settings)

    def test_automatic_sample_rate(self):
        self.engine.sample_rate = 22050
        config = replace(self.config, device=8)
        self.sounddevice.check_output_settings.reset_mock()
        self.sounddevice.check_output_settings.side_effect = [RuntimeError("Invalid sample rate"), None]
        self.sounddevice.query_devices.return_value = {"default_samplerate": 44100.0}
        with patch.dict(sys.modules, {"sounddevice": self.sounddevice}):
            player = AudioPlayer(config, self.engine)
        self.sounddevice.query_devices.assert_called_once_with(8, kind="output")
        self.assertEqual(self.sounddevice.check_output_settings.call_args_list, [
            call(device=8, samplerate=22050, channels=1, dtype="int16"),
            call(device=8, samplerate=44100, channels=1, dtype="int16"),
        ])
        with patch.object(player, "_resample", return_value=bytes(1768)) as resample:
            pcm = bytes(884)
            player.play(iter([pcm]), Operator())
            resample.assert_called_once_with(pcm)
        self.sounddevice.RawOutputStream.assert_called_once_with(
            device=8, samplerate=44100, channels=1, dtype="int16"
        )
        self.assertEqual([len(entry.args[0]) for entry in self.stream.write.call_args_list], [1764, 4])

    def test_explicit_sample_rate(self):
        self.sounddevice.check_output_settings.reset_mock()
        config = replace(self.config, sample_rate=48000)
        with patch.dict(sys.modules, {"sounddevice": self.sounddevice}):
            player = AudioPlayer(config, self.engine)
        self.sounddevice.check_output_settings.assert_called_once_with(
            device=None, samplerate=48000, channels=1, dtype="int16"
        )
        self.sounddevice.query_devices.assert_not_called()
        with patch.object(player, "_resample", return_value=bytes(96)) as resample:
            player.play(iter([bytes(2)]), Operator())
            resample.assert_called_once_with(bytes(2))
        self.sounddevice.RawOutputStream.assert_called_once_with(
            device=None, samplerate=48000, channels=1, dtype="int16"
        )

    def test_explicit_native_sample_rate(self):
        config = replace(self.config, sample_rate=self.engine.sample_rate)
        with patch.dict(sys.modules, {"sounddevice": self.sounddevice}):
            player = AudioPlayer(config, self.engine)
        with patch.object(player, "_resample") as resample:
            player.play(iter([bytes(2)]), Operator())
            resample.assert_not_called()

    def test_real_resampling(self):
        try:
            from sox_effects import effect_names
            effect_names()
        except (ImportError, RuntimeError) as error:
            self.skipTest(f"Native SoX library unavailable: {error}")

        self.engine.sample_rate = 22050
        for rate in (44100, 48000):
            with self.subTest(rate=rate):
                self.stream.write.reset_mock()
                config = replace(self.config, sample_rate=rate)
                with patch.dict(sys.modules, {"sounddevice": self.sounddevice}):
                    player = AudioPlayer(config, self.engine)
                player.play(iter([bytes(22050 * 2)]), Operator())
                written = sum(len(entry.args[0]) for entry in self.stream.write.call_args_list)
                self.assertEqual(written, rate * 2)

    def test_cancel_during_resampling(self):
        config = replace(self.config, sample_rate=48000)
        with patch.dict(sys.modules, {"sounddevice": self.sounddevice}):
            player = AudioPlayer(config, self.engine)
        operation = Operator()

        def resample(chunk):
            operation.cancel()
            return bytes(96)

        with patch.object(player, "_resample", side_effect=resample):
            player.play(iter([bytes(2)]), operation)
        self.stream.write.assert_not_called()
        self.stream.abort.assert_called_once()
        self.stream.close.assert_called_once()

    def test_unsupported_explicit_sample_rate(self):
        self.sounddevice.check_output_settings.side_effect = RuntimeError("Invalid sample rate")
        with patch.dict(sys.modules, {"sounddevice": self.sounddevice}):
            with self.assertRaisesRegex(ValueError, "audio.sample_rate 22050 Hz.*Invalid sample rate"):
                AudioPlayer(replace(self.config, sample_rate=22050), self.engine)
        self.sounddevice.query_devices.assert_not_called()
        self.sounddevice.RawOutputStream.assert_not_called()

    def test_unsupported_default_sample_rate(self):
        self.sounddevice.check_output_settings.reset_mock()
        self.sounddevice.check_output_settings.side_effect = RuntimeError("Invalid sample rate")
        self.sounddevice.query_devices.return_value = {"default_samplerate": 44100.0}
        with patch.dict(sys.modules, {"sounddevice": self.sounddevice}):
            with self.assertRaisesRegex(RuntimeError, "Invalid sample rate"):
                AudioPlayer(self.config, self.engine)
        self.assertEqual(self.sounddevice.check_output_settings.call_args_list, [
            call(device=None, samplerate=1000, channels=1, dtype="int16"),
            call(device=None, samplerate=44100, channels=1, dtype="int16"),
        ])
        self.sounddevice.RawOutputStream.assert_not_called()

    def test_pcm_volume_and_drain(self):
        operation = Operator()
        pcm = array("h", [1000, -1000]).tobytes()
        self.player.play(iter([pcm]), operation)
        expected = array("h", [500, -500]).tobytes()
        self.stream.write.assert_called_once_with(expected)
        self.stream.stop.assert_called_once()
        self.stream.abort.assert_not_called()
        self.stream.close.assert_called_once()

    def test_cancel_stops_writes_and_synthesis(self):
        operation = Operator()
        self.stream.write.side_effect = lambda data: operation.cancel()
        next_sentence = Mock()

        def chunks():
            yield bytes(200)
            next_sentence()
            yield bytes(200)

        self.player.play(chunks(), operation)
        self.stream.write.assert_called_once()
        next_sentence.assert_not_called()
        self.stream.abort.assert_called_once()
        self.stream.stop.assert_not_called()
        self.stream.close.assert_called_once()

    def test_playback_error_closes_stream(self):
        self.stream.write.side_effect = RuntimeError("write failed")
        with self.assertRaisesRegex(RuntimeError, "write failed"):
            self.player.play(iter([bytes(40)]), Operator())
        self.stream.abort.assert_called_once()
        self.stream.close.assert_called_once()

    def test_piper_streaming_api(self):
        piper = Mock()
        voice = piper.PiperVoice.load.return_value
        voice.config.sample_rate = 22050
        voice.synthesize.side_effect = lambda *args, **kwargs: iter([
            Mock(audio_int16_bytes=b"\x00\x00"),
            Mock(audio_int16_bytes=b"\x01\x00"),
        ])
        with patch.dict(sys.modules, {"piper_tts": piper}), \
                patch.object(PiperEngine, "_ensure_model", return_value=self.config.model):
            engine = PiperEngine(self.config)
        self.assertEqual(engine.sample_rate, 22050)
        self.assertEqual(list(engine.synthesize("hello")), [b"\x00\x00", b"\x01\x00"])
        self.assertEqual(list(engine.synthesize("again")), [b"\x00\x00", b"\x01\x00"])
        piper.PiperVoice.load.assert_called_once_with(self.config.model)
        piper.SynthesisConfig.assert_called_once_with(
            noise_scale=0.667, noise_w_scale=1.0, length_scale=1.15
        )
        engine.close()


if __name__ == "__main__":
    unittest.main()
