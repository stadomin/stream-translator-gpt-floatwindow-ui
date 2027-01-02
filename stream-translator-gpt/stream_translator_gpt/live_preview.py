"""Live subtitles: translate the unfinished sentence about once per second.

Kept apart from the pipeline so upstream merges only meet small hooks. Previews are
display-only. The final recognition and translation replace them as usual.
"""
from __future__ import annotations

import importlib
import threading
import time
from collections import OrderedDict
from dataclasses import replace
from datetime import datetime, timezone

from .common import LatestPartialSlot, TranslationTask
from .provisional_translator import ProvisionalEvent, ProvisionalTranslatorController
from .settled_sentences import BreathWatcher, SentenceSettler

MODE = "live_translate"
INTERVAL_S = 1.0
MIN_GAP_S = 0.8  # checks right after a tiny pause must not add translations
MAX_UPDATES = 90
SEPARATOR = "\ue000"  # between settled sentences and the unfinished rest; strip() keeps it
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


def translate(client, text: str, earlier=()) -> str:
    """Translate unfinished text with the real context, without ever entering that context."""
    task = TranslationTask(None, (0, 0), segment_id=0)
    # Snapshot before the text is set, so the draft is never registered as a pending source.
    client.submit_source(task)
    if earlier:
        _add_context(client, task, earlier)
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


def _add_context(client, task, earlier) -> None:
    """Let the model see the sentences before this one in the same unfinished segment."""
    window = getattr(getattr(client, "hy_mt2_context", None) or client, "_sources", None)
    limit = getattr(window, "maxlen", None)
    if limit:
        task._source_snapshot = (*task._source_snapshot, *earlier)[-limit:]


class SettledTranslations:
    """Translates settled sentences once, then only the unfinished rest."""

    def __init__(self, translate_one):
        self._translate_one = translate_one
        self._done = OrderedDict()

    def __call__(self, text: str) -> str:
        *settled, rest = text.split(SEPARATOR)
        lines = []
        for i, sentence in enumerate(settled):
            key = tuple(settled[:i + 1])
            if key not in self._done:
                self._done[key] = self._translate_one(sentence, settled[:i])
                if len(self._done) > 64:
                    self._done.popitem(last=False)
            lines.append(self._done[key])
        if rest:
            try:
                lines.append(self._translate_one(rest, settled))
            except Exception:
                if not lines:
                    raise  # Otherwise the settled sentences are still worth showing.
        return "".join(lines)


def create_controller(translator, emit, is_primary_busy, *, clock=time.monotonic, sleep=time.sleep):
    if translator is None:
        return None

    def translate_when_idle(text, earlier=()):
        # Finished sentences go first. Waiting beats skipping, which would leave a gap.
        deadline = clock() + IDLE_WAIT_S
        while is_primary_busy() and clock() < deadline:
            sleep(0.02)
        return translate(translator.llm_client, text, earlier)

    return LivePreviewController(mode="provisional_translate", translate_fn=SettledTranslations(translate_when_idle),
                                 emit_fn=emit, deliver_superseded=True, clock=clock)


class LivePreviewController(ProvisionalTranslatorController):
    """Shows original and translation together, so the line never blinks back to untranslated."""

    def __init__(self, *, clock=time.monotonic, **kwargs):
        super().__init__(**kwargs)
        self._last_translation = {}
        self._settled = {}
        self._clock = clock
        self._last_accepted = (None, 0.0)

    def submit_original_only(self, segment_id: int, original_text: str) -> bool:
        with self._cv:
            last_id, accepted_at = self._last_accepted
            if last_id == segment_id and self._clock() - accepted_at < MIN_GAP_S:
                return False
            return self._submit_rest(segment_id, original_text.strip())

    def settle(self, segment_id: int, sentence: str) -> bool:
        """Put a finished sentence in place; later previews only change what comes after it."""
        with self._cv:
            if segment_id in self._finalized:
                return False
            self._settled.setdefault(segment_id, []).append(sentence)
            return self._submit_rest(segment_id, "")

    def _submit_rest(self, segment_id, rest):
        text = SEPARATOR.join([*self._settled.get(segment_id, ()), rest])
        if self._last_original.get(segment_id) == text or not self.submit(segment_id, text):
            return False
        self._last_original[segment_id] = text
        self._last_accepted = (segment_id, self._clock())
        return True

    def _deliver(self, event):
        if event.translated:
            self._last_translation[event.segment_id] = event.translated
        super()._deliver(replace(event, original=event.original.replace(SEPARATOR, "")))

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
            self._settled.pop(segment_id, None)
        super().mark_finalized(segment_id)

    def cancel(self, segment_id: int):
        with self._cv:
            self._last_translation.pop(segment_id, None)
            self._settled.pop(segment_id, None)
        return super().cancel(segment_id)


def attach(slicer, transcriber, controller, trigger_s: float) -> LatestPartialSlot:
    """Preview unfinished speech every second and settle each sentence once it is over."""
    slot = create_slot()
    slicer.enable_early_partial(slot, min(trigger_s, INTERVAL_S), INTERVAL_S, MAX_UPDATES)
    full = getattr(transcriber, "transcribe_sentence", None)
    if callable(full):
        slicer.breath = BreathWatcher()
        transcriber.settler = SentenceSettler(full, controller.settle)
    return slot


def create_slot() -> LatestPartialSlot:
    # One decode per second may take longer than the default limits before it costs final latency.
    return LatestPartialSlot(slow_ms=700.0, pause_ms=1200.0, hard_pause_ms=2500.0)
