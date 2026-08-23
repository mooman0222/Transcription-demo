#!/usr/bin/env python3
"""
Whisper + pyannote を組み合わせた音声文字起こし・話者分離スクリプト

使い方:
    python transcribe_diarize.py audio.wav \\
        --hf-token hf_xxx \\
        --model large-v3 \\
        --language ja \\
        --output result.txt

事前準備:
    - Hugging Face アカウントで pyannote/speaker-diarization-3.1 と
      pyannote/segmentation-3.0 の利用規約に同意し、アクセストークンを取得する。
    - トークンは --hf-token か環境変数 HF_TOKEN で渡す。

出力形式: txt(話者付き) / srt / vtt
"""

import argparse
import os
import sys
from pathlib import Path


def fmt_ts(seconds: float, sep=",", ms_digits=3) -> str:
    """秒数を SRT/VTT 用のタイムスタンプ形式 (HH:MM:SS,mmm) に変換する。"""
    ms = round(seconds * 1000)
    h, rem = divmod(ms, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:0{ms_digits}d}"


def fmt_txt_ts(seconds: float) -> str:
    ms = round(seconds * 1000)
    h, rem = divmod(ms, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_asr(args) -> tuple:
    from faster_whisper import WhisperModel

    device = resolve_device(args.device)
    compute_type = args.compute_type
    if compute_type == "auto":
        compute_type = "float16" if device == "cuda" else "int8"
    model = WhisperModel(args.model, device=device, compute_type=compute_type)
    return model, device


def transcribe(model, audio: str, language: str | None) -> tuple[list, object]:
    segments, info = model.transcribe(
        audio,
        language=language or None,
        word_timestamps=True,
        vad_filter=True,
    )
    return list(segments), info


def load_diarizer(token: str, device: str):
    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        token=token,
    )
    if device == "cuda":
        import torch

        pipeline.to(torch.device("cuda"))
    return pipeline


def diarize(pipeline, audio: str, min_speakers, max_speakers):
    kwargs = {}
    if min_speakers is not None:
        kwargs["min_speakers"] = min_speakers
    if max_speakers is not None:
        kwargs["max_speakers"] = max_speakers
    return pipeline(audio, **kwargs)


def normalize_diarization(result):
    """pyannote 3.x (Annotation) と 4.x (DiarizeOutput) の両方に対応する。"""
    if hasattr(result, "exclusive_speaker_diarization"):
        return result.exclusive_speaker_diarization
    if hasattr(result, "speaker_diarization"):
        return result.speaker_diarization
    return result


def assign_speakers(segments, diarization) -> list[tuple]:
    """Whisper の各セグメントに対し、重複時間が最大の話者を割り当てる。"""
    turns = list(diarization.itertracks(yield_label=True))
    assigned = []
    for seg in segments:
        seg_start, seg_end = seg.start, seg.end
        best_speaker, best_overlap = None, 0.0
        for turn, _, speaker in turns:
            overlap = max(0.0, min(seg_end, turn.end) - max(seg_start, turn.start))
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = speaker
        if best_speaker is None or best_overlap <= 0.0:
            best_speaker = "UNKNOWN"
        assigned.append((seg_start, seg_end, best_speaker, seg.text.strip()))
    return assigned


def merge_segments(assigned: list[tuple], gap: float = 0.3) -> list[tuple]:
    """同一話者が連続するセグメントを、指定ギャップ以内なら結合する。"""
    merged = []
    for start, end, speaker, text in assigned:
        if not merged:
            merged.append((start, end, speaker, text))
            continue
        p_start, p_end, p_speaker, p_text = merged[-1]
        if p_speaker == speaker and start - p_end <= gap:
            merged[-1] = (p_start, end, speaker, " ".join((p_text + " " + text).split()))
        else:
            merged.append((start, end, speaker, text))
    return merged


def load_audio_16k(path: str):
    """PyAV で音声を 16kHz モノラル float32 の numpy 配列にデコードする。"""
    import av
    import numpy as np

    container = av.open(path)
    try:
        stream = container.streams.audio[0]
    except IndexError:
        container.close()
        sys.exit(f"Error: {path} に音声ストリームが含まれていません")
    resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)

    def _collect(frame):
        out = resampler.resample(frame)
        if out is None:
            return
        if isinstance(out, (list, tuple)):
            chunks.extend(out)
        else:
            chunks.append(out)

    chunks = []
    for frame in container.decode(stream):
        if frame is not None:
            _collect(frame)
    _collect(None)
    container.close()
    if not chunks:
        sys.exit("Error: 音声ストリームをデコードできませんでした")
    return np.concatenate([c.to_ndarray().reshape(-1) for c in chunks])


def get_turns(diarization, min_turn: float = 0.2) -> list[tuple]:
    """話者分離結果から (start, end, speaker) のリストを作る。極端に短い区間は除外。"""
    turns = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        if turn.end - turn.start >= min_turn:
            turns.append((turn.start, turn.end, speaker))
    return turns


def map_segment_to_chunk(
    seg_start: float,
    seg_end: float,
    offsets,
    chunk_starts: list[float],
    chunk_ends: list[float],
) -> tuple[int, float, float] | None:
    """連結音声上のセグメントを元タイムラインのチャンクにマッピングする。

    - セグメントの中心位置でチャンクを選ぶ（境界跨ぎの話者誤割当を防ぐ）
    - タイムスタンプはチャンクの元区間内にクリップする
    - 空区間になった場合は None を返す
    """
    import numpy as np

    mid = (seg_start + seg_end) / 2
    idx = int(np.searchsorted(offsets, mid, side="right") - 1)
    idx = min(max(idx, 0), len(chunk_starts) - 1)
    orig_start = chunk_starts[idx] + (seg_start - offsets[idx])
    orig_end = chunk_starts[idx] + (seg_end - offsets[idx])
    upper = chunk_ends[idx]
    if idx + 1 < len(chunk_starts):
        upper = min(upper, chunk_starts[idx + 1])
    orig_start = max(orig_start, chunk_starts[idx])
    orig_end = min(orig_end, upper)
    if orig_end <= orig_start:
        return None
    return idx, orig_start, orig_end


def transcribe_trimmed(model, audio: str, language: str | None, turns, padding: float = 0.25):
    """無音を除去した音声を再文字起こしし、元タイムラインのタイムスタンプにマッピングする。"""
    import numpy as np

    sr = 16000
    waveform = load_audio_16k(audio)
    full_duration = waveform.shape[0] / sr

    chunks, chunk_starts, chunk_ends, chunk_speakers = [], [], [], []
    for start, end, speaker in turns:
        s = max(0, int((start - padding) * sr))
        e = min(waveform.shape[0], int((end + padding) * sr))
        if e - s <= 0:
            continue
        chunks.append(waveform[s:e])
        chunk_starts.append(s / sr)
        chunk_ends.append(e / sr)
        chunk_speakers.append(speaker)
    if not chunks:
        sys.exit("Error: 話者区間が見つかりませんでした")

    trimmed = np.concatenate(chunks)
    print(
        f"      無音除去: {full_duration:.1f}s -> {trimmed.shape[0] / sr:.1f}s ({len(chunks)} 区間)",
        file=sys.stderr,
    )

    segments, info = transcribe(model, trimmed, language)

    offsets = np.concatenate([[0.0], np.cumsum([len(c) / sr for c in chunks[:-1]])])
    assigned = []
    for seg in segments:
        mapped = map_segment_to_chunk(
            seg.start, seg.end, offsets, chunk_starts, chunk_ends
        )
        if mapped is None:
            continue
        idx, orig_start, orig_end = mapped
        assigned.append((orig_start, orig_end, chunk_speakers[idx], seg.text.strip()))
    return assigned, info


def write_txt(entries, fh):
    for start, end, speaker, text in entries:
        fh.write(f"[{speaker} {fmt_txt_ts(start)} --> {fmt_txt_ts(end)}] {text}\n")


def write_srt(entries, fh):
    for i, (start, end, speaker, text) in enumerate(entries, 1):
        fh.write(f"{i}\n")
        fh.write(f"{fmt_ts(start, sep=',')} --> {fmt_ts(end, sep=',')}\n")
        fh.write(f"{speaker}: {text}\n\n")


def write_vtt(entries, fh):
    fh.write("WEBVTT\n\n")
    for start, end, speaker, text in entries:
        fh.write(f"{fmt_ts(start, sep='.')} --> {fmt_ts(end, sep='.')}\n")
        fh.write(f"{speaker}: {text}\n\n")


def get_hf_token(args) -> str:
    token = args.hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        sys.exit(
            "Error: pyannote に必要な Hugging Face トークンがありません。\n"
            "--hf-token で指定するか、環境変数 HF_TOKEN を設定してください。"
        )
    return token


def main() -> None:
    parser = argparse.ArgumentParser(description="Whisper + pyannote による文字起こし・話者分離")
    parser.add_argument("audio", help="入力音声ファイル (wav/mp3 など)")
    parser.add_argument("--model", default="large-v3", help="Whisper モデルサイズ (例: base, small, large-v3)")
    parser.add_argument("--language", default=None, help="音声言語 (例: ja, en)。未指定なら自動検出")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="実行デバイス")
    parser.add_argument("--compute-type", default="auto", help="Whisper の計算精度 (float16/int8/auto)")
    parser.add_argument("--hf-token", default=None, help="Hugging Face アクセストークン (pyannote 用)")
    parser.add_argument("--min-speakers", type=int, default=None, help="最小話者数 (任意)")
    parser.add_argument("--max-speakers", type=int, default=None, help="最大話者数 (任意)")
    parser.add_argument("--merge-gap", type=float, default=0.3, help="同一話者セグメントを結合する最大ギャップ(秒)")
    parser.add_argument("--remove-silence", action="store_true", help="pyannote の発話区間のみを連結した音声で文字起こしする（無音除去）")
    parser.add_argument("--turn-padding", type=float, default=0.25, help="発話区間の前後に残す余白(秒)。--remove-silence 時のみ有効")
    parser.add_argument("--output", default=None, help="出力ファイル。拡張子 .srt/.vtt/.txt で形式を選択。省略時は out/<音声ファイル名>.txt")
    args = parser.parse_args()

    if not Path(args.audio).is_file():
        sys.exit(f"Error: 音声ファイルが見つかりません: {args.audio}")

    if (
        args.min_speakers is not None
        and args.max_speakers is not None
        and args.min_speakers > args.max_speakers
    ):
        parser.error("--min-speakers は --max-speakers 以下にしてください")

    token = get_hf_token(args)

    print(f"[1/3] Whisper モデルを読み込み中: {args.model} ({args.device})", file=sys.stderr)
    try:
        model, device = load_asr(args)
    except Exception as exc:
        sys.exit(f"Error: Whisper モデルの読み込みに失敗しました: {exc}")

    print("[2/3] pyannote 話者分離パイプラインを読み込み中", file=sys.stderr)
    try:
        pipeline = load_diarizer(token, device)
    except Exception as exc:
        sys.exit(
            "Error: pyannote 話者分離パイプラインの読み込みに失敗しました。"
            f"トークンの有効性と利用規約への同意を確認してください。\n詳細: {exc}"
        )

    try:
        diarization = normalize_diarization(
            diarize(pipeline, args.audio, args.min_speakers, args.max_speakers)
        )
    except Exception as exc:
        sys.exit(f"Error: 話者分離に失敗しました: {exc}")

    print(f"[3/3] 文字起こし + 話者分離を実行中: {args.audio}", file=sys.stderr)
    if args.remove_silence:
        turns = get_turns(diarization)
        assigned, info = transcribe_trimmed(model, args.audio, args.language, turns, args.turn_padding)
    else:
        segments, info = transcribe(model, args.audio, args.language)
        assigned = assign_speakers(segments, diarization)

    if args.language is None:
        print(f"      検出言語: {info.language} (信頼度 {info.language_probability:.2f})", file=sys.stderr)

    entries = merge_segments(assigned, gap=args.merge_gap)

    out = args.output
    if not out:
        out_dir = Path("out")
        out_dir.mkdir(exist_ok=True)
        out = out_dir / f"{Path(args.audio).stem}.txt"
    fmt = Path(out).suffix.lower().lstrip(".")
    if fmt not in ("txt", "srt", "vtt"):
        fmt = "txt"
    with open(out, "w", encoding="utf-8") as fh:
        {"txt": write_txt, "srt": write_srt, "vtt": write_vtt}[fmt](entries, fh)
    print(f"出力完了: {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
