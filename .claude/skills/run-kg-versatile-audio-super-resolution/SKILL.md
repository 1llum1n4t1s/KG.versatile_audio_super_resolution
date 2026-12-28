---
name: run-kg-versatile-audio-super-resolution
description: kagayoi-audiosr（AudioSR の音声超解像。CLI と Gradio 画面）の起動、実行、画面操作、スクリーンショット、動作確認、テストを行うときに使う。
---

Python のライブラリ・CLI（`audiosr`）と Gradio 画面（`app.py`）。`.claude/skills/run-kg-versatile-audio-super-resolution/driver.py` が画面を起動し、headless の Chrome で音声を送信して撮影する（使用中の画面には何も出ない）。
コマンドはすべてリポジトリ直下の pwsh で実行する。必要なもの: uv、インストール済みの Chrome。

## 画面を起動して 1 件処理する（モデル無し）

```powershell
uv run --isolated --no-project --python 3.14 --with-requirements requirements.txt --with playwright python .claude/skills/run-kg-versatile-audio-super-resolution/driver.py
```

`output: 48000 Hz 384000 samples` と `OK: …\ui.png` が出れば成功。`ui.png` は Input Audio と Output Audio の両方に波形がある。画像は開いて確かめる。出力先は `%TEMP%\run-skills\KG.versatile_audio_super_resolution`（`--out` で変更）。

## CLI の引数を確かめる

```powershell
$env:PYTHONPATH = (Get-Location).Path
uv run --isolated --no-project --python 3.14 --with-requirements requirements.txt python -m audiosr --help
```

## テスト（1 ファイル）

```powershell
$env:PYTHONPATH = (Get-Location).Path
uv run --isolated --no-project --python 3.14 --with-requirements requirements.txt --with "pytest>=9.2.0,<10" pytest -q tests/test_app.py
```

## 限界と注意

- **driver は推論を代役にするので、音質やモデルの動作は確かめられない。** 読み込み・リサンプル・分割・クロスフェード・画面は本物のコード。
- 実モデル（`basic`、約 6 GB）の CPU 推論は、空きメモリ約 7.6 GB の環境では 1 GB を切ったため中断した。実推論は空きに余裕があるときだけ行い、`$env:HF_HUB_OFFLINE = '1'` で新規ダウンロードを止める。
- `app.py` を直接起動して Submit するとモデルを読み込む（未取得なら約 6 GB をダウンロードする）。
