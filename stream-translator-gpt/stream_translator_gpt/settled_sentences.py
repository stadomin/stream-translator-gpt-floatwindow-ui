"""Settle each sentence as soon as it is spoken, while the whole segment is still going on.

People often talk for ten seconds without a pause the voice detector accepts. Cutting the
audio at every sentence made recognition and translation worse, so the segment stays whole.
Finished sentences inside it are recognized by the full recognizer right away and stay put
on screen; the final subtitle of the whole segment corrects them afterwards.
"""
from __future__ import annotations

import re

import numpy as np

from .common import SAMPLE_RATE

TERMINALS = "。！？!?"
MIN_SENTENCE_S = 1.2   # very short pieces recognize and translate badly
MIN_NEXT_CHARS = 3     # a full stop right at the end of the audio is usually a guess
MIN_REST_S = 0.5
SEARCH_BEFORE_S = 0.25  # token times mark where a word starts, so stay close to the next one
CONTEXT_S = 4.0
CHECK_AFTER_S = 0.4    # look again this long after a tiny pause
QUIET_FRAMES = 8       # 80 ms; shorter gaps are mostly consonants
QUIET_RATIO = 0.25     # 12 dB below the speaker's level
WINDOW = int(0.02 * SAMPLE_RATE)
# The model writes a full stop after any cut-off text, so only endings that rarely go on count.
_FINAL = re.compile(r"(?:です|でした|ます|ました|ません|ましょう|でしょう|ください|なさい|かな|だよ|だね|よね|じゃん|だろう?)"
                    r"(?:か|かね|ね|よ|よね|な|わ|わね)?[ーぁ〜]*[。！？!?]+$")
# Speech that goes on like this belongs to the sentence before it: "...みたい。な人は".
_CONTINUES = re.compile(r"みたい|って|という|と思|とか|けど|から|ので|のに|んだ|んで|な[人感の]|[ねよかわしなと][、。！？!?]")
_SPOKEN = re.compile(r"[^\W_]")


def _spoken(text: str) -> int:
    return 1 if text.startswith("<0x") else len(_SPOKEN.findall(text))


def find_end(audio, tokens, times) -> int | None:
    """Sample where the last finished sentence ends, judged by the speech that follows it."""
    if not tokens or len(tokens) != len(times):
        return None
    following, next_time = 0, None
    for i in range(len(tokens) - 1, 0, -1):
        token = tokens[i]
        if any(mark in token for mark in TERMINALS) and not token.startswith("<0x"):
            last = next((times[j] for j in range(i, -1, -1) if _spoken(tokens[j])), None)
            if (following >= MIN_NEXT_CHARS and last is not None and next_time > last
                    and not _CONTINUES.match("".join(tokens[i + 1:]).lstrip("、 "))):
                if last < MIN_SENTENCE_S:
                    return None  # Earlier sentences are shorter still.
                return _quietest(audio, max(last + 0.04, next_time - SEARCH_BEFORE_S), next_time)
        if _spoken(token):
            following += _spoken(token)
            next_time = times[i]
    return None


def _quietest(audio, start_s: float, end_s: float) -> int | None:
    """The quietest 20 ms between two words, so neither loses a sound."""
    start = int(start_s * SAMPLE_RATE)
    end = min(len(audio), max(int(end_s * SAMPLE_RATE), start + WINDOW))
    if end - start < WINDOW:
        return None
    power = np.square(np.asarray(audio[start:end], dtype=np.float64))
    total = np.concatenate(([0.0], np.cumsum(power)))
    return start + int(np.argmin(total[WINDOW:] - total[:-WINDOW])) + WINDOW // 2


class BreathWatcher:
    """Notices the tiny pauses between sentences that are too short to end a segment."""

    def __init__(self):
        self._quiet = 0

    def resumed(self, frame, speech_rms: float | None) -> int:
        """Length in frames of the pause that this loud 10 ms frame just ended, or 0."""
        if not speech_rms:
            return 0
        if float(np.sqrt(np.mean(np.square(frame, dtype=np.float64)))) < speech_rms * QUIET_RATIO:
            self._quiet += 1
            return 0
        pause, self._quiet = self._quiet, 0
        return pause if pause >= QUIET_FRAMES else 0


class SentenceSettler:
    """Runs on the recognizer thread and remembers how much of the open segment is settled."""

    def __init__(self, transcribe, on_settled):
        self._transcribe = transcribe
        self.on_settled = on_settled
        self._segment_id = None
        self._done = self._tried = 0
        self._shown = ""

    def open_audio(self, job):
        """Audio that still needs a preview; None when there is too little of it."""
        if job.segment_id != self._segment_id:
            self._segment_id, self._done, self._tried, self._shown = job.segment_id, 0, 0, ""
        rest = job.audio[self._done:job.pause_at or None]
        return rest if len(rest) >= MIN_REST_S * SAMPLE_RATE else None

    def finished(self, job, audio, result) -> int | None:
        """Sample in job.audio where a newly finished sentence ends."""
        try:
            tokens, times, text = list(result.tokens), [float(t) for t in result.timestamps], str(result.text)
        except (AttributeError, TypeError, ValueError, UnicodeError):
            return None  # This model gives no token times.
        if job.pause_at and len(audio) >= MIN_SENTENCE_S * SAMPLE_RATE and _FINAL.search(text.strip()):
            end = self._done + len(audio)
        else:
            end = find_end(audio, tokens, times)
            end = None if end is None else self._done + end
        return end if end is not None and end > self._tried else None

    def recognize(self, job, end: int) -> str:
        """Full recognition, hearing the earlier sentences too but returning only the new one."""
        self._tried = end
        context = job.audio[max(0, self._done - round(CONTEXT_S * SAMPLE_RATE)):self._done]
        text = self._transcribe(job.audio[self._done:end], context, self._shown).strip()
        if text:
            self._done, self._shown = end, text
        return text
