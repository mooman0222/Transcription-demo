# Whisper + pyannote 音声文字起こし・話者分離

[faster-whisper](https://github.com/SYSTRAN/faster-whisper) による音声文字起こしと、
[pyannote.audio](https://github.com/pyannote/pyannote-audio) による話者分離を組み合わせたスクリプトです。
各発話に話者ラベルとタイムスタンプを付与した議事録風のテキストを生成します。

## 機能

- Whisper (large-v3 など) による高精度な文字起こし（日本語・英語ほか多言語対応、言語自動検出）
- pyannote speaker-diarization-3.1 による話者分離と、各セグメントへの話者割り当て
- 同一話者の連続セグメントの自動マージ
- `--remove-silence`: pyannote の発話区間のみを連結した音声で文字起こし
  （無音部分で Whisper が同じ文を重複認識する問題を軽減）
- 出力形式: txt（話者・時刻付き）/ srt / vtt
- CUDA GPU 対応（自動判定）

## セットアップ

### 1. 依存パッケージのインストール

```bash
pip install -r requirements.txt
```

ffmpeg も必要です（音声デコード用。PyAV/torchcodec が参照します）。

```bash
# Debian/Ubuntu
sudo apt-get install -y ffmpeg
```

### 2. Hugging Face トークンの準備

pyannote のモデルを使用するため、Hugging Face アカウントで下記の利用規約に同意してください:

- https://huggingface.co/pyannote/speaker-diarization-3.1
- https://huggingface.co/pyannote/segmentation-3.0

同意後、[Settings > Access Tokens](https://huggingface.co/settings/tokens) で Read 権限のトークンを発行します。
トークンは環境変数 `HF_TOKEN` か `--hf-token` で渡します:

```bash
export HF_TOKEN=hf_xxxxxxxx
```

## 使い方

```bash
python transcribe_diarize.py 音声ファイル.mp3
```

実行すると `out/<音声ファイル名>.txt` に話者・時刻付きのテキストが出力されます。

出力例:

```
[SPEAKER_00 00:03:26.998 --> 00:03:32.897] 授業料支援の所得制限撤廃を 区市町村の給食費の負担軽減を
[SPEAKER_01 00:03:33.697 --> 00:03:42.097] 物価高支援について都民の生活をしっかり支えるとともに事業者の経営の活性化を図るべき
```

### 主なオプション

| オプション | 説明 |
| --- | --- |
| `--model` | Whisper モデルサイズ（既定: `large-v3`。`base` / `small` などに変更可） |
| `--language` | 音声言語を指定（例: `ja`, `en`）。未指定なら自動検出 |
| `--device` | `auto` / `cuda` / `cpu`（既定: `auto`） |
| `--min-speakers` / `--max-speakers` | 話者数のヒント（分離精度の改善に有効） |
| `--remove-silence` | 無音を除去してから文字起こし（重複認識の軽減） |
| `--turn-padding` | 発話区間の前後に残す余白（秒、既定: 0.25） |
| `--merge-gap` | 同一話者セグメントを結合する最大ギャップ（秒、既定: 0.3） |
| `--output` | 出力先。拡張子で形式選択（`.txt` / `.srt` / `.vtt`） |
| `--hf-token` | Hugging Face トークン（環境変数 `HF_TOKEN` でも可） |

### 推奨実行例

```bash
# 日本語の会議音声を無音除去付きで処理
python transcribe_diarize.py meeting.mp3 --language ja --remove-silence

# SRT 字幕ファイルとして出力
python transcribe_diarize.py meeting.mp3 --output out/meeting.srt
```

## 注意点

- MP3 などはメタデータの再生時間と実データ長のずれで pyannote が失敗することがあるため、
  事前に WAV へ変換してから実行してください:

  ```bash
  ffmpeg -i input.mp3 -ac 1 -ar 16000 input.wav
  ```

- 話者ラベル（`SPEAKER_00` 等）は識別用の通し番号であり、実際の人物名とは対応しません。
- 音源にエコーやクロストークが含まれる場合、同一文の重複が残ることがあります（実音声の重複のため無音除去では対処できません）。
- 初回実行時は Whisper モデル（large-v3 で約 3GB）と pyannote モデルのダウンロードが発生します。