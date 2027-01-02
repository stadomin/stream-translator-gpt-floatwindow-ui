"""Live preview: the unfinished sentence is translated about once per second, display-only."""
import queue
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from stream_translator_gpt import asr_hotwords, live_preview
from stream_translator_gpt.audio_slicer import AudioSlicer
from stream_translator_gpt.common import SAMPLE_RATE, TranslationTask
from stream_translator_gpt.pipeline_runner import create_provisional_controller
from stream_translator_gpt.sherpa_onnx_transcriber import SherpaOnnxTranscriber

OPTIONS = {"emit_json_events": True, "provisional_translation_mode": "live_translate"}


@pytest.fixture(autouse=True)
def translate_every_update(monkeypatch):
    monkeypatch.setattr(live_preview, "MIN_GAP_S", 0.0)


class Client:
    llm_type = "GPT"

    def __init__(self, reply=lambda text: f"譯:{text}"):
        self.reply, self.submitted = reply, []

    def submit_source(self, task):
        self.submitted.append(task.transcript)

    def translate(self, task):
        task.translation = self.reply(task.transcript)
        task.translation_failed = not task.translation


def controller(client, events, busy=False):
    translator = SimpleNamespace(llm_client=client, is_busy=busy, _in_flight=None)
    return create_provisional_controller(OPTIONS, translator, events.append, primary_queue=queue.SimpleQueue())


def test_each_update_shows_original_and_translation_together():
    events = []
    live = controller(Client(), events)
    for text in ("今日はとても", "今日はとてもいい", "今日はとてもいい"):
        live.submit_original_only(5, text)
        live.flush_sync()
    assert [(e["original"], e["translated"]) for e in events] == [
        ("今日はとても", "譯:今日はとても"), ("今日はとてもいい", "譯:今日はとてもいい")]
    assert all(e["state"] == "provisional" for e in events)
    live.mark_finalized(5)
    assert not live.submit_original_only(5, "今日はとてもいい天気")


def test_slow_translation_still_reaches_the_screen_when_newer_text_waits():
    events, started, release = [], threading.Event(), threading.Event()

    def reply(text):
        started.set()
        release.wait(5)
        return f"譯:{text}"

    live = controller(Client(reply), events)
    live.start()
    live.submit_original_only(1, "最初のことば")
    assert started.wait(5)
    live.submit_original_only(1, "最初のことばの続き")
    release.set()
    for _ in range(200):
        if len(events) == 2:
            break
        time.sleep(0.01)
    live.stop()
    assert [e["original"] for e in events] == ["最初のことば", "最初のことばの続き"]
    assert events[0]["revision"] < events[1]["revision"]


def test_result_after_the_final_subtitle_is_dropped():
    events = []
    live = controller(Client(lambda text: live.mark_finalized(1) or "遅い"), events)
    live.submit_original_only(1, "最初のことば")
    live.flush_sync()
    assert events == []


def test_failed_update_keeps_the_previous_preview():
    events = []
    live = controller(Client(lambda text: ""), events)
    live.submit_original_only(1, "最初のことば")
    live.flush_sync()
    assert events == [] and live.stats().errors == 1


def test_waits_for_the_finished_sentence_first():
    order, states = [], iter([True, True, False])
    translator = SimpleNamespace(llm_client=Client(lambda text: order.append("preview") or "譯"))
    live = live_preview.create_controller(translator, lambda event: None, lambda: next(states),
                                          sleep=lambda s: order.append("wait"))
    live.submit_original_only(1, "最初のことば")
    live.flush_sync()
    assert order == ["wait", "wait", "preview"]


def test_draft_never_enters_translation_context():
    from stream_translator_gpt.llm_translator import LLMClient
    client = LLMClient(llm_type=LLMClient.LLM_TYPE.GPT, model="hy-mt3", prompt="x", history_size=3,
                       api_key="k", proxy=None, use_json_result=False, model_family="hy_mt2", translation_target_language="Traditional Chinese",
                       hy_mt2_native_mt3=True)
    seen = []

    class Adapter:
        def translate(self, client, task):
            seen.append(task._source_snapshot)
            task.translation = "草稿"

    client.provider_adapter = Adapter()
    done = TranslationTask(None, (0, 1))
    done.transcript, done.translation = "前の文です", "前一句"
    client.submit_source(done)
    client.finish_source(done)
    before = tuple(client._sources), tuple(client.history_pairs)
    assert live_preview.translate(client, "まだ話して") == "草稿"
    assert seen == [("前の文です",)]
    assert (tuple(client._sources), tuple(client.history_pairs)) == before
    assert not client._pending_sources


def test_slicer_interval_is_configurable():
    slicer = AudioSlicer.__new__(AudioSlicer)
    slicer.enable_early_partial(live_preview.create_slot(), 1.0, live_preview.INTERVAL_S, live_preview.MAX_UPDATES)
    assert slicer._early_partial_interval_samples == SAMPLE_RATE
    assert slicer._early_partial_max_updates == live_preview.MAX_UPDATES


@pytest.mark.parametrize("fails", [False, True])
def test_previews_use_a_greedy_decoder_beside_hotwords(fails):
    def recognizer(name):
        return SimpleNamespace(
            create_stream=lambda **kw: SimpleNamespace(accept_waveform=lambda *a: None, result=SimpleNamespace(text="")),
            decode_stream=lambda stream: setattr(stream.result, "text", name))

    asr = SherpaOnnxTranscriber.__new__(SherpaOnnxTranscriber)
    asr.spec, asr.num_threads, asr._sherpa = SimpleNamespace(family="haas_transducer"), 6, object()
    calls = []

    def create(sherpa, *, boost=True, num_threads=None):
        calls.append((boost, num_threads))
        if fails:
            raise RuntimeError("no memory")
        return recognizer("greedy")

    asr._create_recognizer = create
    asr.recognizer = recognizer("plain")
    asr.prepare_partial()
    assert calls == []  # Without hotwords the main decoder is already greedy.

    asr.recognizer = asr_hotwords.HotwordRecognizer(recognizer("hotwords"), set())
    asr.prepare_partial()
    for _ in range(200):
        if not asr._partial_loading:
            break
        time.sleep(0.01)
    assert calls == [(False, 3)]
    assert asr.transcribe_partial(np.zeros(160, dtype=np.float32)) == ("hotwords" if fails else "greedy")


def test_warm_up_loads_the_api_library_only_for_compatible_servers(monkeypatch):
    loaded = []
    monkeypatch.setattr(live_preview.importlib, "import_module", loaded.append)
    live_preview.warm_up(SimpleNamespace(llm_client=Client())).join(5)
    assert loaded == ["openai.resources.chat"]
    assert live_preview.warm_up(SimpleNamespace(llm_client=SimpleNamespace(llm_type="Gemini"))) is None
    assert live_preview.warm_up(None) is None


def test_finished_original_keeps_the_draft_translation_on_screen():
    events = []
    live = controller(Client(), events)
    assert not live.show_finished_original(1, "短い文です")  # No draft yet: the normal event is sent.
    live.submit_original_only(1, "最初のことば")
    live.flush_sync()
    assert live.show_finished_original(1, "最初の言葉です")
    assert (events[-1]["original"], events[-1]["translated"]) == ("最初の言葉です", "譯:最初のことば")
    assert events[-1]["state"] == "provisional" and events[-1]["revision"] > events[0]["revision"]
    live.mark_finalized(1)
    assert not live.show_finished_original(1, "最初の言葉です") and live._last_translation == {}


@pytest.mark.parametrize("shown", [True, False])
def test_segmenter_skips_its_untranslated_event_only_when_a_draft_is_shown(monkeypatch, shown):
    from stream_translator_gpt import common
    from stream_translator_gpt.subtitle_segmenter import SubtitleSegmenter
    sent = []
    monkeypatch.setenv("STREAM_TRANSLATOR_STRUCTURED_ORIGINAL", "1")
    monkeypatch.setattr(common, "emit_subtitle_event", sent.append)
    segmenter = SubtitleSegmenter(assembler_enabled=False, print_result=True)
    segmenter.on_finished_original = lambda segment_id, text: shown
    source, output = queue.SimpleQueue(), queue.SimpleQueue()
    task = TranslationTask(None, (0, 1))
    task.transcript = "今日はいい天気です。"
    source.put(task)
    source.put(None)
    segmenter.loop(source, output)
    assert output.get(timeout=5) is task
    assert len(sent) == (0 if shown else 1)
