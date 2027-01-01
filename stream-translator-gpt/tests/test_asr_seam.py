import pytest

from stream_translator_gpt.asr_seam import new_tokens


def rest(previous, tokens, cut=4.0):
    return "".join(new_tokens([t for t, _ in tokens], [s for _, s in tokens], cut, previous))


@pytest.mark.parametrize("previous,tokens,expected", [
    # Late token times repeated what was already shown.
    ("牛丼を食べたんだけど。", [("食べ", 3.5), ("たんだ", 3.8), ("けど", 4.0), ("、", 4.2), ("キ", 4.5)], "、キ"),
    ("だからこたつ", [("だから", 3.5), ("こ", 4.0), ("た", 4.08), ("つ", 4.16), ("を", 4.3)], "を"),
    # An early token time dropped the first character of the new line.
    ("マミーの宝を", [("宝", 3.5), ("を", 3.7), ("カ", 3.95), ("ラ", 4.1), ("オケ", 4.2)], "カラオケ"),
    # One token covers both sides of the cut.
    ("痛めたりもしたんです。", [("もした", 3.8), ("んですけど", 4.1), ("、", 4.4)], "けど、"),
    # The previous line ends with a character guessed from cut audio.
    ("配信の準備をしたな", [("準備", 3.5), ("をした", 3.9), ("んだよね", 4.1)], "んだよね"),
])
def test_continues_after_what_was_shown(previous, tokens, expected):
    assert rest(previous, tokens) == expected


def test_keeps_words_that_are_really_said_twice():
    tokens = [("すごい", 3.5), ("やばい", 3.8), ("やばい", 4.2), ("よ", 4.5)]
    assert rest("すごいやばい", tokens) == "やばいよ"


@pytest.mark.parametrize("previous", ["", "全然違う文章", "と"])
def test_uses_token_times_when_the_previous_line_does_not_match(previous):
    assert rest(previous, [("です", 3.7), ("か", 3.9), ("次", 4.0), ("は", 4.2)]) == "次は"


def test_match_far_from_the_cut_is_ignored():
    assert rest("今日は", [("今日は", 1.0), ("雨", 3.9), ("です", 4.1)]) == "です"


def test_byte_tokens_are_not_split():
    tokens = [("宝を", 3.7), ("<0xE3>", 3.9), ("<0x81>", 3.9), ("<0x82>", 3.9), ("る", 4.1)]
    assert rest("この宝を", tokens) == "<0xE3><0x81><0x82>る"
