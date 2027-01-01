# 検証と品質測定

## 検証境界

開発用ハーネスの実行例（実checkpointを使用）:

```shell
python tools/benchmark_samplers.py --reference reference.flac \
  --config ddim:50:1.0:uniform --config ddim:20:0.0:trailing \
  --config dpmpp2m:20::trailing --config dpmpp2m:30::trailing
```

復元音声は`--output_dir`へ保存する。各構成の数値と差分spectrogramは下記の境界で評価し、
シートが不要なら`--no_spectrograms`を指定する。通常テストと任意のROCm実機検証の
実行手順は[AGENTS.md](../../AGENTS.md#必須検証コマンド)を参照する。

単体テストはI/O、実特徴抽出、padding、chunk、shape、seed、引数、checkpoint loader、package
metadataを検証する。`basic`と`speech`は各約6.18 GBのため、通常テストは生成モデルをmockし、
実checkpointを使うend-to-end品質評価とGPU memory測定は含めない。

samplerと低域置換は実checkpointなしでも数値で検証する。`dpmpp2m`は1次で`ddim_eta=0.0`の
DDIMと一致すること、batch化した低域置換がlibrosa実装と一致すること、mel置換が元の走査loopと
一致すること、`trailing`が全step数で最終timestepへ到達し`uniform`が割り切れるstep数で到達しない
ことを、stub modelと合成信号で確認する。step数と品質のtrade-off、および低域置換を
CPUとGPUのどちらで回すべきかは数値等価では決まらないため、`tools/benchmark_samplers.py`で
実機のGPUと実checkpointを使って測る。

品質測定には帯域の広いreferenceが要る。`tools/benchmark_samplers.py`はreferenceが実際に内容を
持つ帯域を検出してその範囲だけで採点し、reference帯域より上の生成量は誤差ではなく別項目として
報告する。この検出は**最大binからの相対**ではなく**その録音自身のノイズフロアからの相対**で行う。
音楽は基音から大きく下がった位置でも内容を持ち続けるため（96 kHzのピアノ録音は16 kHzで-88 dB）、
ピーク相対で切ると判定できる帯域のほとんどを捨ててしまう。実測では、既知の12.4 kHzブリック
ウォールを持つspeechで13.1 kHz、ピアノで14.8 kHzを返し、合成brick wallに実録音相当のノイズフロア
（-40〜-80 dB）を載せた場合は誤差+1〜+14 binに収まる。

**noise的な帯域は包絡で測る。** bin単位のLSDは推定がreferenceとbin毎に一致することを要求
するが、noiseは正しく復元しても一致しない。同じ摩擦音・拍手の2つのdrawは全binで異なりながら
同じ音に聞こえるため、正しい復元が無音と同点になる。そこで1/3オクターブ帯域のエネルギー包絡
同士のlog距離（`envelope_band_distance`）を併記する。「どの帯域に・どの時刻に・どれだけの
エネルギーがあるか」はnoiseでも判定できる唯一の量であり、合成検証では同一帯域の別drawを
0.086、無音を大差で罰する（bin単位LSDは別drawに0.795を課す）。tonalな素材では2指標の順位が
一致することをピアノの実測で確認した（両指標ともtrailing系が上位、uniform/20が劣化入力以下）。

この2本目の物差しで`example/speech.wav`を再採点しても、**全構成が劣化入力に負けたままだった**
（包絡で最良2.456 対 基準1.597）。つまりspeechの敗因は指標の盲点ではなく、このclipに対して
modelがエネルギーを誤った帯域・時刻に置いていることにある。無音区間に生成物を置くと包絡は
大きく罰する。順位の警告（`ranking_is_unresolved`）は両距離が2%の改善を出せないときだけ出す。

**無音へ足したノイズは専用の列で測る。** spectrogram可視化で、`example/speech.wav`の後半6.6秒が
デジタル無音で、modelがそこ一面にヒスを敷いていることが判明した。2つの距離はこれをclip全体へ
薄めてしまうので、referenceの静かなframe（下位1/4）だけを取り出し、そこへ復元が足したlevelを
dBで報告する（`quiet_frame_excess_db`、正＝ヒス追加）。判定ゲートの列に加え、ML最適化ループの
成功・失敗判定材料として使う。

**spectrogramシートは差分マップ込みで自動出力する。** 「黒い帯域が埋まった」表示は、内容が
正しくても間違っていても同じに見えるため、単体では判定にならない。各構成のシートは
reference・劣化入力・復元に加えて、reference との符号付き差分（赤＝過剰、青＝構造の取り逃し）で
終わる。シートのパスはJSON reportに数値と並べて記録し、ループが両方を消費できるようにする。
matplotlibが無い環境では警告して数値だけで続行する。referenceが帯域制限されていると、モデルが本来行うべき高域生成が減点対象になり、構成
同士を分離できなくなる。どの構成も劣化入力に勝てない場合は順位を未確定として警告する。
