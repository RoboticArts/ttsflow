"""Lifecycle and single FIFO speech worker."""

import logging
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock, Thread, current_thread

from .config import DEFAULT_CONFIG, load_config
from .effects import AudioEffects
from .engine import create_engine
from .operator import Operator
from .player import AudioPlayer


_SHUTDOWN = object()
_LOG = logging.getLogger(__name__)


class TTSManager:
    def __init__(self) -> None:
        self._lock = Lock()
        self._worker = None
        self._closing = False
        self._close_done = None
        self._closing_thread = None
        self._active: Operator[bool] | None = None

    def initialize(
        self, config_path: str | Path | None = None, *, model_path: str | Path | None = None
    ) -> None:
        path = Path(config_path).expanduser().resolve() if config_path is not None else DEFAULT_CONFIG
        with self._lock:
            if self._closing:
                raise RuntimeError("TTS is closing")
            if self._worker is not None:
                if path == self._config_path and load_config(path, model_path=model_path) == self._config:
                    return
                raise RuntimeError("TTS is already initialized with another configuration; close it first")

            config = load_config(path, model_path=model_path)
            engine = create_engine(config)
            try:
                effects = (
                    AudioEffects(config.audio_effects, engine.sample_rate)
                    if config.audio_effects.enabled else None
                )
                player = AudioPlayer(config, engine)
            except BaseException:
                engine.close()
                raise

            self._config_path = path
            self._config = config
            self._engine = engine
            self._player = player
            self._effects = effects
            self._queue = Queue()
            self._worker = Thread(target=self._worker_loop, name="tts-worker", daemon=True)
            try:
                self._worker.start()
            except BaseException:
                self._worker = None
                self._release_resources()
                raise

    def speak(self, text: str) -> Operator[bool]:
        if not isinstance(text, str):
            raise TypeError("Speech text must be a string")
        if not text.strip():
            raise ValueError("Speech text must not be empty")
        with self._lock:
            if self._worker is None or self._closing:
                raise RuntimeError("TTS is not accepting speech requests; initialize it first")
            operation = Operator[bool](cancel_callback=self._cancel_operation)
            self._queue.put((text, operation))
            return operation

    def _cancel_operation(self, operation: Operator[bool]) -> None:
        with self._lock:
            if self._active is operation:
                # The worker will observe the cancellation request and stop.
                return
        # A queued operation can be completed immediately by the manager.
        # The worker will skip it when it retrieves its queue entry.
        operation._set_result(False, notify_async=True)

    def _worker_loop(self):
        while True:
            item = self._queue.get()
            try:
                if item is _SHUTDOWN:
                    return
                text, operation = item
                with self._lock:
                    running = not self._closing and not operation.is_cancellation_requested()
                    if running:
                        self._active = operation
                if not running:
                    operation.cancel()
                    operation._set_result(False, notify_async=True)
                    continue

                succeeded = False
                try:
                    if not operation.is_cancellation_requested():
                        chunks = self._engine.synthesize(text)
                        if self._effects is not None:
                            chunks = self._effects.process(chunks, operation.is_cancellation_requested)
                        self._player.play(chunks, operation)
                        succeeded = not operation.is_cancellation_requested()
                except Exception:
                    _LOG.exception("Speech operation failed")
                finally:
                    try:
                        operation._set_result(succeeded)
                    finally:
                        with self._lock:
                            self._active = None
            finally:
                self._queue.task_done()

    def close(self) -> None:
        with self._lock:
            worker = self._worker
            if worker is None:
                return
            if self._closing:
                # The worker and the thread performing shutdown cannot
                # wait for the in-progress close().
                if current_thread() in (worker, self._closing_thread):
                    return
                close_done = self._close_done
            elif current_thread() is worker:
                raise RuntimeError("Call close() outside the speech worker's result callback")
            else:
                close_done = None
                self._closing = True
                self._close_done = Event()
                self._closing_thread = current_thread()
                active = self._active
                pending = []
                while True:
                    try:
                        _, operation = self._queue.get_nowait()
                    except Empty:
                        break
                    pending.append(operation)
                    self._queue.task_done()
                self._queue.put(_SHUTDOWN)

        if close_done is not None:
            close_done.wait()
            return

        if active is not None:
            active.cancel()
        for operation in pending:
            operation.cancel()
            operation._set_result(False, notify_async=True)
        worker.join()
        with self._lock:
            try:
                self._release_resources()
            finally:
                self._worker = None
                self._closing = False
                self._closing_thread = None
                self._close_done.set()
                self._close_done = None

    def _release_resources(self):
        try:
            self._player.close()
        finally:
            try:
                self._engine.close()
            finally:
                self._player = None
                self._engine = None
                self._effects = None
                self._queue = None
