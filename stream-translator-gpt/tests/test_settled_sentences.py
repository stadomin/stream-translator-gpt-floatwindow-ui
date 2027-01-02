"""Finished sentences are settled on screen while their segment is still open; the final is untouched."""
import queue
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from stream_translator_gpt import live_preview
from stream_translator_gpt.audio_slicer import AudioSlicer
from stream_translator_gpt.audio_transcriber import AudioTranscriber
from stream_translator_gpt.common import SAMPLE_RATE, PartialASRJob
from stream_translator_gpt.pipeline_runner import create_provisional_controller
from stream_translator_gpt.settled_sentences import BreathWatcher, SentenceSettler, find_end
from stream_translator_gpt.sherpa_onnx_transcriber import SherpaOnnxTranscriber


def speech(seconds, quiet_at=None):
    audio = np.full(round(seconds * SAMPLE_RATE), 0.2, dtype=np.float32)
    if quiet_at is not None:
        start = round(quiet_at * SAMPLE_RATE)
        audio[start:start + 480] = 0.0
    return audio


TOKENS = ["いい", "天", "気", "です", "。", "明日", "も", "晴"]
TIMES = [0.2, 0.6, 0.9, 1.3, 1.4, 1.8, 2.1, 2.3]


def heard(text="", tokens=(), times=()):
    return SimpleNamespace(text=text, tokens=list(tokens), timestamps=list(times))


def test_sentence_ends_in_the_quiet_gap_before_the_next_one():
    assert 1.6 <= find_end(speech(2.6, quiet_at=1.6), TOKENS, TIMES) / SAMPLE_RATE <= 1.63


@pytest.mark.parametrize("tokens,times", [
    (TOKENS[:5], TIMES[:5]),                         # Nothing follows: the full stop may be a guess.
    (TOKENS[:6], TIMES[:6]),                         # Too little follows.
    (["うん", "。", *TOKENS[5:]], [0.2, 0.3, 0.6, 0.9, 1.1]),  # Too short to stand alone.
    (["いい", "天", "気", "、", "明日", "も", "晴"], [0.2, 0.9, 1.4, 1.5, 1.8, 2.1, 2.3]),
    ([*TOKENS[:5], "な", "人", "は"], TIMES),         # The sentence goes on.
    (TOKENS, TIMES[:-1]),
    ([], []),
])
def test_keeps_listening_without_a_reliable_sentence_end(tokens, times):
    assert find_end(speech(2.6), tokens, times) is None


def test_a_long_last_word_is_not_split():
    tokens, times = ["あ", "、", "すみません", "。", "大", "丈夫", "です"], [0.2, 0.3, 1.3, 1.4, 2.0, 2.2, 2.5]
    assert find_end(speech(2.8, quiet_at=1.5), tokens, times) / SAMPLE_RATE >= 1.75


@pytest.mark.parametrize("text,finished", [
    ("落ち着いてください。", True), ("懐かしいですね。", True), ("飼えませんか?", True), ("見てんのかなー。", True),
    ("私、アニスちゃん大好きだった。", False), ("焦りが結構あったなって。", False), ("ジャケットをね。", False),
    ("そう思います", False), ("今この配信。", False)])
def test_only_unmistakable_endings_count_at_a_pause(text, finished):
    settler = SentenceSettler(None, None)
    job = SimpleNamespace(segment_id=1, audio=speech(2.0), pause_at=round(1.9 * SAMPLE_RATE))
    audio = settler.open_audio(job)
    assert len(audio) == job.pause_at
    assert settler.finished(job, audio, heard(text)) == (job.pause_at if finished else None)
    job.pause_at = 0  # The same text at a regular time proves nothing.
    assert settler.finished(job, settler.open_audio(job), heard(text)) is None


def test_settler_hears_earlier_sentences_but_previews_only_the_rest():
    calls = []
    replies = iter(["いい天気です。", "", "次です。"])
    settler = SentenceSettler(lambda audio, context, shown: calls.append((len(audio), len(context), shown)) or next(replies), None)
    job = SimpleNamespace(segment_id=1, audio=speech(5.0), pause_at=0)
    assert len(settler.open_audio(job)) == 5 * SAMPLE_RATE
    assert settler.recognize(job, 2 * SAMPLE_RATE) == "いい天気です。"
    assert len(settler.open_audio(job)) == 3 * SAMPLE_RATE
    # A failed attempt is not repeated at the same place and settles nothing.
    assert settler.recognize(job, 4 * SAMPLE_RATE) == ""
    job.pause_at = 4 * SAMPLE_RATE
    assert settler.finished(job, settler.open_audio(job), heard("次です。")) is None
    job.pause_at = 0
    assert settler.recognize(job, 5 * SAMPLE_RATE) == "次です。"
    assert calls == [(32000, 0, ""), (32000, 32000, "いい天気です。"), (48000, 32000, "いい天気です。")]
    assert settler.open_audio(job) is None
    assert len(settler.open_audio(SimpleNamespace(segment_id=2, audio=speech(1.0), pause_at=0))) == SAMPLE_RATE
    assert settler.finished(job, speech(1.0), None) is None
    assert settler.finished(job, speech(1.0), SimpleNamespace(text="はい")) is None


def test_steady_speech_and_single_quiet_frames_are_not_a_pause():
    watcher = BreathWatcher()
    loud, quiet = np.full(160, 0.2), np.zeros(160)
    assert watcher.resumed(loud, None) == 0
    assert {watcher.resumed(f, 0.2) for f in [loud, quiet, loud, quiet, quiet, loud]} == {0}
    assert [watcher.resumed(f, 0.2) for f in [quiet] * 9 + [loud, loud]] == [0] * 9 + [9, 0]


class Vad:
    started = False

    def process_native_events(self, audio):
        for i in range(0, len(audio), 160):
            yield audio[i:i + 160], SimpleNamespace(is_speech=True, is_speech_start=not self.started, is_speech_end=False)
            self.started = True

    def take_pending_audio(self):
        return np.zeros(0, dtype=np.float32)


def test_a_tiny_pause_is_checked_at_once_and_the_segment_stays_whole(monkeypatch):
    monkeypatch.setattr("stream_translator_gpt.audio_slicer.create_vad_adapter", lambda *a, **k: Vad())
    slicer = AudioSlicer(min_audio_length=0.7, max_audio_length=10, target_audio_length=3,
                         continuous_no_speech_threshold=0.5, dynamic_no_speech_threshold=True,
                         prefix_retention_length=0.25, vad_threshold=0.35, dynamic_vad_threshold=True,
                         slicing_mode="omnivad_native")
    transcriber = SimpleNamespace(transcribe_sentence=lambda *a: "", settler=None)
    slot = live_preview.attach(slicer, transcriber, SimpleNamespace(settle=None), 2.0)
    jobs = []
    monkeypatch.setattr(slot, "offer", lambda job: jobs.append(job) or True)
    audio = speech(3.0)
    audio[round(1.5 * SAMPLE_RATE):round(1.6 * SAMPLE_RATE)] = 0.001
    source, output = queue.SimpleQueue(), queue.SimpleQueue()
    for i in range(0, len(audio), 480):
        source.put(audio[i:i + 480])
    source.put(None)
    slicer.loop(source, output)
    assert [(round(len(j.audio) / SAMPLE_RATE, 1), round(j.pause_at / SAMPLE_RATE, 2)) for j in jobs] == [
        (1.0, 0), (1.6, 1.55), (2.0, 0)]
    task = output.get(timeout=5)
    assert np.array_equal(task.audio, audio) and output.get(timeout=5) is None


def test_models_without_sentence_decoding_keep_plain_previews(monkeypatch):
    slicer = AudioSlicer.__new__(AudioSlicer)
    transcriber = SimpleNamespace(settler=None)
    live_preview.attach(slicer, transcriber, SimpleNamespace(settle=None), 2.0)
    assert slicer.breath is None and transcriber.settler is None


@pytest.mark.parametrize("final_waiting", [False, True])
def test_settled_sentence_replaces_the_draft_unless_a_final_is_waiting(final_waiting):
    class Fake(AudioTranscriber):
        def transcribe(self, audio, initial_prompt=None):
            return "", None

        def transcribe_partial(self, audio):
            self._partial_result = heard("いい天気です。明日も晴", TOKENS, TIMES)
            waiting.put("final") if final_waiting else None
            return "いい天気です。明日も晴"

    waiting, drafts, settled = queue.SimpleQueue(), [], []
    fake = Fake(whisper_filters="", print_result=False, output_timestamps=False, disable_transcription_context=True)
    fake.partial_slot = live_preview.create_slot()
    fake.on_partial_transcript = lambda segment_id, text: drafts.append(text)
    fake.settler = SentenceSettler(lambda *a: "いい天気です。", lambda segment_id, text: settled.append((segment_id, text)))
    fake._process_partial_job(PartialASRJob(7, fake.partial_slot.generation, speech(2.6), 0, 0.0), waiting)
    assert (settled, drafts) == (([], ["いい天気です。明日も晴"]) if final_waiting else ([(7, "いい天気です。")], []))


def test_sentence_decode_leaves_the_final_state_alone():
    asr = SherpaOnnxTranscriber.__new__(SherpaOnnxTranscriber)
    asr._decode_ms, asr._drop_reason, asr._previous_text = 12.0, "x", "前の文"
    asr.transcribe = lambda samples: setattr(asr, "_decode_ms", 99.0) or ("単独", None)
    asr._decode_with_context = lambda samples, context, shown: setattr(asr, "_drop_reason", None) or (shown + "続き", None)
    assert asr.transcribe_sentence(speech(1.0), np.zeros(0), "") == "単独"
    assert asr.transcribe_sentence(speech(1.0), speech(1.0), "前") == "前続き"
    assert (asr._decode_ms, asr._drop_reason, asr._previous_text) == (12.0, "x", "前の文")


class Client:
    llm_type = "GPT"

    def __init__(self, fail=()):
        self._sources = deque(["前の字幕"], maxlen=2)
        self.seen, self.fail = [], fail

    def submit_source(self, task):
        task._source_snapshot = tuple(self._sources)

    def translate(self, task):
        self.seen.append((task.transcript, task._source_snapshot))
        task.translation = "" if task.transcript in self.fail else f"<{task.transcript}>"
        task.translation_failed = not task.translation


def controller(client, events):
    translator = SimpleNamespace(llm_client=client, is_busy=False, _in_flight=None)
    return create_provisional_controller({"emit_json_events": True, "provisional_translation_mode": "live_translate"},
                                         translator, events.append, primary_queue=queue.SimpleQueue())


def test_settled_translation_stays_while_the_rest_changes():
    events, client, now = [], Client(), [10.0]
    live = controller(client, events)
    live._clock = lambda: now[0]
    for step in (lambda: live.settle(1, "いい天気です。"), lambda: live.submit_original_only(1, "明日も"),
                 lambda: live.submit_original_only(1, "明日も晴れ"), lambda: live.settle(1, "明日も晴れます。")):
        now[0] += 1.0
        assert step()
        live.flush_sync()
    assert [(e["original"], e["translated"]) for e in events] == [
        ("いい天気です。", "<いい天気です。>"),
        ("いい天気です。明日も", "<いい天気です。><明日も>"),
        ("いい天気です。明日も晴れ", "<いい天気です。><明日も晴れ>"),
        ("いい天気です。明日も晴れます。", "<いい天気です。><明日も晴れます。>")]
    # Settled once, and later lines see it as context without entering the real history.
    assert [text for text, _ in client.seen].count("いい天気です。") == 1
    assert client.seen[-1] == ("明日も晴れます。", ("前の字幕", "いい天気です。"))
    assert list(client._sources) == ["前の字幕"]
    live.mark_finalized(1)
    assert live._settled == {} and not live.settle(1, "遅い文です。")


def test_drafts_are_paced_but_settled_sentences_never_wait():
    live = controller(Client(), [])
    now = [10.0]
    live._clock = lambda: now[0]
    assert live.submit_original_only(1, "今日はいい")
    now[0] += 0.4
    assert not live.submit_original_only(1, "今日はいい天気")
    assert live.settle(1, "今日はいい天気です。")
    assert live.submit_original_only(2, "次の字幕です")


def test_failed_draft_still_shows_the_settled_sentence():
    events = []
    live = controller(Client(fail={"まだ途中で"}), events)
    live.settle(1, "いい天気です。")
    live._last_accepted = (None, 0.0)
    live.submit_original_only(1, "まだ途中で")
    live.flush_sync()
    assert events[-1]["translated"] == "<いい天気です。>"
