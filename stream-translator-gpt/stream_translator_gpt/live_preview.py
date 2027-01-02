"""Live subtitles: translate the unfinished sentence about once per second.

Kept apart from the pipeline so upstream merges only meet small hooks. Previews are
display-only. The final recognition and translation replace them as usual.
"""
from __future__ import annotations

import importlib
import threading
import time
from datetime import datetime, timezone

from .common import LatestPartialSlot, TranslationTask
from .provisional_translator import ProvisionalEvent, ProvisionalTranslatorController

MODE = "live_translate"
INTERVAL_S = 1.0
MAX_UPDATES = 30
TIMEOUT_S = 3.0
IDLE_WAIT_S = 1.0


def enabled(options) -> bool:
    return str(options.get("provisional_translation_mode") or "").strip().lower() == MODE


def warm_up(translator) -> threading.Thread | None:
    """Load the API library while audio starts; on a cold disk it cost the first line up to 10 s."""
    if getattr(getattr(translator, "llm_client", None), "llm_type", None) != "GPT":
        return None

    def load():
        try:
            importlib.import_module("openai.resources.chat")
        except Exception:
            pass  # The first translation reports a real problem.

    thread = threading.Thread(target=load, daemon=True)
    thread.start()
    return thread


def translate(client, text: str) -> str:
    """Translate unfinished text with the real context, without ever entering that context."""
    task = TranslationTask(None, (0, 0), segment_id=0)
    # Snapshot before the text is set, so the draft is never registered as a pending source.
    client.submit_source(task)
    task.transcript = text
    task._translation_attempts = 1
    task._translation_timeout = TIMEOUT_S
    task._preview_deadline = time.perf_counter() + TIMEOUT_S
    task.start_time = datetime.now(timezone.utc)
    client.translate(task)
    result = (task.translation or "").strip()
    if task.translation_failed or not result:
        # The controller drops the update, so the previous preview stays on screen.
        raise RuntimeError("live preview translation failed")
    return result


def create_controller(translator, emit, is_primary_busy, *, clock=time.monotonic, sleep=time.sleep):
    if translator is None:
        return None

    def translate_when_idle(text):
        # Finished sentences go first. Waiting beats skipping, which would leave a gap.
        deadline = clock() + IDLE_WAIT_S
        while is_primary_busy() and clock() < deadline:
            sleep(0.02)
        return translate(translator.llm_client, text)

    return LivePreviewController(mode="provisional_translate", translate_fn=translate_when_idle, emit_fn=emit,
                                 deliver_superseded=True)


class LivePreviewController(ProvisionalTranslatorController):
    """Shows original and translation together, so the line never blinks back to untranslated."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._last_translation = {}

    def submit_original_only(self, segment_id: int, original_text: str) -> bool:
        text = original_text.strip()
        with self._cv:
            if self._last_original.get(segment_id) == text:
                return False
        accepted = self.submit(segment_id, text)
        if accepted:
            with self._cv:
                self._last_original[segment_id] = text
        return accepted

    def _deliver(self, event):
        if event.translated:
            self._last_translation[event.segment_id] = event.translated
        super()._deliver(event)

    def show_finished_original(self, segment_id: int, text: str) -> bool:
        """Show the final original above the latest draft until the final translation arrives."""
        with self._cv:
            draft = self._last_translation.get(segment_id)
            if not draft or segment_id in self._finalized:
                return False
            self._invalidate(segment_id)
            self._deliver(ProvisionalEvent(self._session, segment_id, self._next(segment_id),
                                           "provisional", text, draft))
            return True

    def mark_finalized(self, segment_id: int) -> None:
        with self._cv:
            self._last_translation.pop(segment_id, None)
        super().mark_finalized(segment_id)

    def cancel(self, segment_id: int):
        with self._cv:
            self._last_translation.pop(segment_id, None)
        return super().cancel(segment_id)


def create_slot() -> LatestPartialSlot:
    # One decode per second may take longer than the default limits before it costs final latency.
    return LatestPartialSlot(slow_ms=700.0, pause_ms=1200.0, hard_pause_ms=2500.0)
