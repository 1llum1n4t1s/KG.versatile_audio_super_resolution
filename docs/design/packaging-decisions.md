# 依存・checkpoint・配布の設計判断

## import副作用を遅延する

公開API、CLI、UI importではモデルstackを読み込まない。SRで使わないCLAPはDDPMの常時構築から
外し、学習用`get_audio_features`とRoBERTaはCLAP実行時まで遅延する。起動時の不要なHub依存と
memory消費を避ける一方、最初の実モデル構築時にはAudioSR checkpoint取得が必要である。

## checkpoint取得をrevisionへ固定する

既定の`basic`と`speech`は、検証済みのHugging Face完全長revisionから取得する。package versionが
同じなら取得時期によって重みが変わらないことを優先し、model更新はrevisionと回帰テストを
明示的に同期する。利用者が指定したlocal checkpoint pathはこの固定対象外である。

## Python 3.14でLibrosa 1系を使う

対応Pythonを3.14へ統一し、通常環境のLibrosaは1系を使う。旧Python向けの環境マーカーを
持たず、`requirements.txt`と`setup.py`の直接依存を同じ単一範囲に保つ。

NumPyは`<2.6`に制限する。Librosaが使うNumbaの正式版はNumPy 2.6未満だけを許し、上限がないと
NumPyの上限を宣言しないNumbaの古いbeta版が選ばれて、Librosaの読込が失敗する。Numbaの正式版が
新しいNumPyに対応したときに上限を見直す。

## accelerator wheelと通常依存を分離する

PyTorch系はOS・accelerator別の公式wheelを先に導入し、通常の依存には固定CUDA indexを
含めない。`torch>=2.12`、`torchvision>=0.27`、`torchaudio>=2.11`の下限は、
CPUの新しいwheelだけでなく版番号が異なるROCmの公式組合せも受け入れるためのもの。
全backendで同じ版番号を要求するより、公式組合せとの互換性を優先する。

## 配布名とPython APIを分離する

PyPIでは本家の`audiosr`配布物と区別するため`kagayoi-audiosr`として公開する。一方、既存の
利用コードとCLI互換性を維持するため、import packageとconsole commandは`audiosr`のままにする。
配布名と実行時名が異なる複雑さは生じるが、フォークの識別性と利用者互換性を両立できる。
