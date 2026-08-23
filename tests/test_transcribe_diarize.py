"""transcribe_diarize.py の純粋ロジックを検証するユニットテスト。

モデル (Whisper / pyannote) や音声ファイルを必要としない関数のみを対象とする。
"""

import io
from types import SimpleNamespace

import numpy as np
import pytest

import transcribe_diarize as td


class _Segment:
    def __init__(self, start, end, text):
        self.start = start
        self.end = end
        self.text = text


class _Turn:
    def __init__(self, start, end):
        self.start = start
        self.end = end


class _FakeDiarization:
    def __init__(self, turns):
        self._turns = turns

    def itertracks(self, yield_label=True):
        return iter([(_Turn(s, e), None, sp) for s, e, sp in self._turns])


# fmt_ts / fmt_txt_ts


def test_fmt_ts_zero():
    assert td.fmt_ts(0) == "00:00:00,000"


def test_fmt_ts_hours_minutes_seconds():
    assert td.fmt_ts(3661.5) == "01:01:01,500"


def test_fmt_ts_custom_separator():
    assert td.fmt_ts(3661.5, sep=".") == "01:01:01.500"


def test_fmt_ts_millisecond_rounding():
    assert td.fmt_ts(0.9996) == "00:00:01,000"


def test_fmt_ts_ms_digits():
    assert td.fmt_ts(0.001, ms_digits=2) == "00:00:00,01"


def test_fmt_txt_ts():
    assert td.fmt_txt_ts(3661.5) == "01:01:01.500"


# merge_segments


def test_merge_same_speaker_within_gap():
    entries = [
        (0.0, 1.0, "SPEAKER_00", "こんにちは"),
        (1.2, 2.0, "SPEAKER_00", "世界"),
    ]
    merged = td.merge_segments(entries, gap=0.3)
    assert merged == [(0.0, 2.0, "SPEAKER_00", "こんにちは 世界")]


def test_merge_does_not_join_different_speakers():
    entries = [
        (0.0, 1.0, "SPEAKER_00", "こんにちは"),
        (1.1, 2.0, "SPEAKER_01", "どうも"),
    ]
    merged = td.merge_segments(entries, gap=0.3)
    assert merged == entries


def test_merge_does_not_join_beyond_gap():
    entries = [
        (0.0, 1.0, "SPEAKER_00", "こんにちは"),
        (2.0, 3.0, "SPEAKER_00", "世界"),
    ]
    merged = td.merge_segments(entries, gap=0.3)
    assert merged == entries


def test_merge_trims_whitespace():
    entries = [
        (0.0, 1.0, "SPEAKER_00", " こんにちは "),
        (1.1, 2.0, "SPEAKER_00", " 世界 "),
    ]
    merged = td.merge_segments(entries, gap=0.3)
    assert merged == [(0.0, 2.0, "SPEAKER_00", "こんにちは 世界")]


# assign_speakers


def test_assign_speaker_with_max_overlap():
    segments = [_Segment(0.0, 5.0, "あ")]  # Aとの重複3秒 > Bとの重複2秒
    diarization = _FakeDiarization([(0.0, 3.0, "A"), (3.0, 7.0, "B")])
    assigned = td.assign_speakers(segments, diarization)
    assert assigned == [(0.0, 5.0, "A", "あ")]


def test_assign_speaker_unknown_without_overlap():
    segments = [_Segment(0.0, 1.0, "あ")]
    diarization = _FakeDiarization([(2.0, 3.0, "A")])
    assigned = td.assign_speakers(segments, diarization)
    assert assigned == [(0.0, 1.0, "UNKNOWN", "あ")]


# get_turns


def test_get_turns_filters_short_segments():
    diarization = _FakeDiarization(
        [(0.0, 0.1, "A"), (0.2, 0.5, "B"), (0.6, 1.2, "C")]
    )
    turns = td.get_turns(diarization, min_turn=0.2)
    assert turns == [(0.2, 0.5, "B"), (0.6, 1.2, "C")]


# write_txt / write_srt / write_vtt


def test_write_txt():
    fh = io.StringIO()
    td.write_txt([(0.0, 1.5, "SPEAKER_00", "こんにちは")], fh)
    assert fh.getvalue() == "[SPEAKER_00 00:00:00.000 --> 00:00:01.500] こんにちは\n"


def test_write_srt():
    fh = io.StringIO()
    td.write_srt([(0.0, 1.5, "SPEAKER_00", "こんにちは")], fh)
    assert fh.getvalue() == (
        "1\n"
        "00:00:00,000 --> 00:00:01,500\n"
        "SPEAKER_00: こんにちは\n\n"
    )


def test_write_vtt():
    fh = io.StringIO()
    td.write_vtt([(0.0, 1.5, "SPEAKER_00", "こんにちは")], fh)
    assert fh.getvalue() == (
        "WEBVTT\n\n"
        "00:00:00.000 --> 00:00:01.500\n"
        "SPEAKER_00: こんにちは\n\n"
    )


# get_hf_token


def test_get_hf_token_from_env(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_env_token")
    args = SimpleNamespace(hf_token=None)
    assert td.get_hf_token(args) == "hf_env_token"


def test_get_hf_token_arg_wins_over_env(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_env_token")
    args = SimpleNamespace(hf_token="hf_arg_token")
    assert td.get_hf_token(args) == "hf_arg_token"


def test_get_hf_token_fallback_env(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hf_fallback_token")
    args = SimpleNamespace(hf_token=None)
    assert td.get_hf_token(args) == "hf_fallback_token"


def test_get_hf_token_missing_exits(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    args = SimpleNamespace(hf_token=None)
    with pytest.raises(SystemExit):
        td.get_hf_token(args)


# map_segment_to_chunk

# 元タイムライン: チャンク0=[1.0,2.5] チャンク1=[3.0,4.5] チャンク2=[5.0,6.5]
# 各チャンク長 1.5s → 連結音声上のオフセット [0.0, 1.5, 3.0]
OFFSETS = np.array([0.0, 1.5, 3.0])
STARTS = [1.0, 3.0, 5.0]
ENDS = [2.5, 4.5, 6.5]


def test_map_segment_inside_first_chunk():
    mapped = td.map_segment_to_chunk(0.1, 0.9, OFFSETS, STARTS, ENDS)
    assert mapped == (0, 1.1, 1.9)


def test_map_segment_by_center_across_boundary():
    # 連結音声上 1.4-1.6 はチャンク0末尾とチャンク1先頭を跨ぐが、中心 1.5 はチャンク1側
    mapped = td.map_segment_to_chunk(1.4, 1.6, OFFSETS, STARTS, ENDS)
    assert mapped == (1, 3.0, 3.1)


def test_map_segment_end_clipped_to_chunk_region():
    # チャンク0の終端(2.5)を超えるセグメントはクリップされる
    mapped = td.map_segment_to_chunk(0.2, 1.6, OFFSETS, STARTS, ENDS)
    assert mapped == (0, 1.2, 2.5)


def test_map_segment_zero_length_returns_none():
    assert td.map_segment_to_chunk(1.5, 1.5, OFFSETS, STARTS, ENDS) is None


def test_map_segment_past_last_chunk_clips_to_last():
    # 連結音声上の末尾を超えるセグメントは最後のチャンクに収める
    mapped = td.map_segment_to_chunk(4.4, 4.9, OFFSETS, STARTS, ENDS)
    assert mapped == (2, 6.4, 6.5)


# transcribe_trimmed


class _FakeWhisperSegments:
    def __init__(self, segments, language="ja"):
        self._segs = segments
        self.language = language
        self.language_probability = 0.95

    def __iter__(self):
        return iter(self._segs)


def test_transcribe_trimmed_maps_segments_to_turns(monkeypatch):
    sr = 16000
    monkeypatch.setattr(
        td, "load_audio_16k", lambda path: np.zeros(5 * sr, dtype=np.float32)
    )
    # チャンク0=[0.75,2.75](話者A) チャンク1=[2.75,4.75](話者B)
    # セグメント [1.5,2.0] は中心 1.75 がチャンク0側 → 話者A
    # セグメント [1.9,2.3] は中心 2.1 がチャンク1側 → 話者B（境界跨ぎの中心判定）
    fake = _FakeWhisperSegments(
        [
            _Segment(0.1, 0.9, "こんにちは"),
            _Segment(1.5, 2.0, "さようなら"),
            _Segment(1.9, 2.3, "おつかれさま"),
        ]
    )
    monkeypatch.setattr(td, "transcribe", lambda model, audio, language: (fake, fake))

    assigned, info = td.transcribe_trimmed(
        "dummy", None, "ja", [(1.0, 2.5, "A"), (3.0, 4.5, "B")]
    )
    assert assigned == [
        (0.85, 1.65, "A", "こんにちは"),
        (2.25, 2.75, "A", "さようなら"),
        (2.75, 3.05, "B", "おつかれさま"),
    ]
    assert info.language == "ja"