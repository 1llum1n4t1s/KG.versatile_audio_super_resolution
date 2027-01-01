# AudioSR fork design

## 目的と範囲

このシステムは、低域通過済み音声を条件として不足する高周波成分を生成し、48 kHzの
音声として出力するAudioSR推論パッケージである。音楽、音声、環境音を同じ推論経路で
扱う。失われた原音の厳密な復元、packet loss修復、低周波ノイズ除去、DirectML実行は
システムの契約に含まれない。

この配布物は推論用途を対象とし、ToyDataset、WebDataset学習backend、phonemeの数値展開は
同梱しない。これらを選択した経路は、欠落シンボルによる偶発的な失敗ではなく、明示的な
非対応エラーを返す。

本リポジトリは`haoheliu/versatile_audio_super_resolution`から分離した独立フォークで、
通常インストール、CLI、ローカルGradioを同じ推論コアへ接続する。

## 主要コンポーネント

| コンポーネント | 責務 |
| --- | --- |
| `audiosr/__init__.py` | 公開APIを遅延exportし、軽量importを維持する。 |
| `audiosr/__main__.py` | `python -m audiosr`と`audiosr`コマンドの引数検証、モデル共有、ファイル反復、保存を行う。 |
| `audiosr/checkpoint.py` | PyTorchのtensor-only読込とSafetensorsの形式分岐を共通化する。 |
| `audiosr/pipeline.py` | device選択、checkpoint読込、特徴batch生成、標準・長尺・batch推論を統括する。 |
| `audiosr/utils.py` | SoundFile読込、48 kHz resampling、正規化、STFT/mel、低域条件、checkpoint取得、出力保存を担う。 |
| `audiosr/lowpass.py` | 推論条件用の低域通過フィルタと出力長整列を行う。 |
| `audiosr/sampling.py` | sampler名と`ddim_eta`の正規化を、torch非依存でmodel・pipeline・CLIへ供給する。 |
| `audiosr/latent_diffusion/` | Latent Diffusion、DDIM/DPM-Solver++ sampler、VAE、HiFi-GAN、条件encoderを実装する。 |
| `audiosr/lora.py` | U-NetへのLoRA注入と、アダプターの保存・照合・読込を行う。 |
| `audiosr/calibration.py` | opt-inの出力較正（帯域・frame別gain）を適用する。 |
| `app.py` | Gradio UI、単一モデルcache、チャンネル別chunk batch、crossfade、UI用変換を担う。 |
| `tests/` | 大容量checkpointを使わず、公開契約、shape、境界、package設定を検証する。 |
| `tools/benchmark_samplers.py` | 実checkpointでsampler構成ごとの所要時間と再構成品質を測る開発用ハーネス。 |
| `tools/prepare_training_pairs.py` | 原音から48 kHz正解PCMとMP3 64/96/128 kbpsの復号PCMを生成・検査し、録音単位のsplit付きmanifestを出力する。 |

## データフローと入出力

入力は48 kHzへ変換し、チャンネルごとに245,760サンプル単位へpaddingして低域条件から生成し、低域を
入力へ置換して元の長さへ戻す。長尺・batch・Gradioの流れと入出力の設計判断は
[推論のデータフローと入出力](docs/design/inference-flow.md)にある。

## 重要な不変条件

- モデル内部、特徴量、既定の出力は48 kHzを前提とする。
- 公開生成結果のshapeはBCT、SoundFileへ渡す直前だけ時間優先の配列へ転置する。
- チャンネル同士を推論前に混合せず、出力チャンネル数と順序を入力に合わせる。
- 短い入力もSTFT前に最低1segmentへpaddingする。生成後のpaddingは利用者へ返さない。
- 低域cutoffが0またはNyquist以上ならfilterを適用せず、入力のcopyを条件として使う。
- 無音と非有限値は0除算やNaNを発生させず有限値として処理する。
- DDIM stepsは1〜1000で、要求数と同数の有効なtimestepを返し、既定50 stepsのscheduleを保つ。
- samplerは`ddim` / `dpmpp2m` / `ddpm`のいずれかで、公開入口とsampler境界の両方で検証する。
  `ddim_eta`は有限の非負値で、`ddim`にだけ作用する。
- timestep spacingは`uniform` / `trailing` / `quad`のいずれかで、既定は`uniform`。
  `trailing`はstep数によらず最ノイズtimestepから開始する。
- `ddim`と`dpmpp2m`はnetwork評価回数をstep数と一致させ、同じalpha列で終端SNRを揃える。`ddpm`はstep数と
  spacingの指定によらず全1000 stepを辿る。
- 同じseedと入力は再現可能にしつつ、Gradioの別batch・別チャンネルは異なる生成seedを使う。
  低域filterの種類は記録・チャンネル単位で固定し、chunk境界では変えない。
- 公開入口の任意整数seedは2の32乗を法として正規化し、同じ剰余なら同じ乱数系列を使う。
- checkpointの形式を拡張子で判別し、pickle由来checkpointは`weights_only=True`で読む。
- 自動取得する`basic`と`speech`のcheckpointは、検証済みHugging Face revisionへ固定する。
- package importとCLI helpはネットワーク、checkpoint、tokenizer、GPU初期化を要求しない。

## 採用済み設計判断

- [samplerとtimestep spacing](docs/design/sampler-design.md): 既定は`ddim` / `uniform`を保ち、素材で優劣が逆転する差は既定にしない。
- [計算量とメモリの最適化](docs/design/accelerator-performance.md): SDPAはNVIDIA CUDAだけに使い、VAE共有はcheckpointの全tensor一致で決める。
- [出力較正](docs/design/output-calibration.md): 生成帯域の過剰エネルギーを抑える較正はopt-inで持つ。
- [依存・checkpoint・配布](docs/design/packaging-decisions.md): importを軽く保ち、checkpointはrevisionへ固定する。
- [圧縮修復の追加学習](docs/design/compression-repair.md): 学習ペア準備とU-Net LoRAは通常推論の経路から分ける。

## 検証境界

通常テストは生成モデルをmockし、実checkpointの品質とGPU memoryは含めない。品質はreferenceが内容を
持つ帯域だけで複数の指標を使って採点する。ハーネスの使い方と指標の理由は
[検証と品質測定](docs/design/quality-measurement.md)にある。
