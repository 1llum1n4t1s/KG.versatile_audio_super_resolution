# 推論のデータフローと入出力

## 標準推論データフロー

1. `load_audio`がSoundFileで`[channels, samples]`のfloat32波形を読み、必要なら
   Torchaudioで48 kHzへresampleする。
2. `super_resolution`は各チャンネルを独立した1次元波形として処理する。
3. `_padded_sample_count`が長さを245,760サンプル（5.12秒）単位へ切り上げる。
4. `_prepare_mono_batch`が有限値化、振幅正規化、padding、STFT、melを生成し、記録・チャンネルで
   固定したfilter種類から低域条件を作る。
5. `LatentDiffusion.generate_batch`が条件latentから生成shapeを決め、選択したsamplerでlatentを
   sampleし、VAEとvocoderを通して波形を生成する。生成はnoiseから始まり対象spectrogramのlatentを
   使わないため、first stage encodeは実行しない。
6. 生成波形の低域を入力の低域へ置換する。batch全体を1回のSTFT/ISTFTで処理し、波形を保持している
   deviceの上で完結させる。
7. 生成波形を入力チャンネルごとの元sample数へtrim/padし、入力のpeakへ揃え、`[1, channels, samples]`へ束ねる。
8. `save_wave`が生成済みの正確なsample数を変えず、SoundFileで48 kHz WAVを保存する。peakが1を超える
   結果は全チャンネル共通のgainで縮小する。`super_resolution`と`super_resolution_long_audio`の戻り値は
   入力と同じ音量のfloatのままにし、較正や
   高レート復元が入力と同じ基準で比較できるよう、縮小は保存時の1か所だけで行う。
   `super_resolution_batch`はpeak約0.5の正規化波形を返し、音量は呼び出し側が戻す。

## 長尺・batch・UIの流れ

- `super_resolution_long_audio`はチャンネルごとに入力をchunkへ分割し、指定したbounded
  batch単位で生成してoverlap区間をcrossfadeし、元の正確な長さへ戻す。acceleratorの
  out-of-memory時は同じchunk群を1件ずつ再試行する。chunk durationはoverlapより長くなければならない。
- `super_resolution_batch`は長さの異なる複数のモノラル波形を共通のpadding長へ揃え、
  1回のモデル呼び出しで処理してから個別長へ戻す。
- Gradioは5.1秒chunkと0.5秒overlapを使い、選択batch size単位で
  `super_resolution_batch`を呼ぶ。生成seedはbatch・チャンネルごとに派生させる一方、
  低域条件用`lowpass_seed`はチャンネル内で固定する。
- Gradioのcacheは1モデルだけを保持する。同名モデルの連続要求は再利用し、
  `basic` / `speech`を切り替えると旧モデルを解放して新しいモデルを構築する。

## SoundFileを通常I/O境界にする

SoundFileはモノラル・複数チャンネルを同じshape契約で読み書きでき、duration取得も行える。
これにより通常推論の一時WAV、`ffprobe`、`ffmpeg` subprocessを除去した。resamplingは
PyTorch tensorとdevice契約へ接続しやすいTorchaudioへ残している。

## チャンネル別推論とBCT契約

モデルの条件生成はモノラルを前提とするため、複数チャンネルは混合せずチャンネルごとに
同じモデルへ通す。計算量はチャンネル数に比例するが、stereo情報と公開shapeを失わない。

## 固定segmentと入力長への復元

モデルの時間解像度に合わせて245,760サンプル単位へpaddingする。任意長入力を扱える代わりに
短い入力でも1segment分を生成する計算コストが生じる。出力側で必ず元長へ戻す。

## 低域条件を記録単位で固定する

推論条件のIIR filter種類はseedから記録・チャンネル単位で1回選び、全chunkとbatchで再利用する。
chunkごとの再抽選を避けることで通過帯域やrippleの差がoverlap境界へ混入しない。Gradioでは
生成の多様性を保つ派生seedと、条件を安定させる`lowpass_seed`を分離する。

## in-memory batchと単一モデルcache

長尺APIとGradioのchunkを一時ファイルへ書かずbatch tensorへまとめ、I/Oとモデル呼び出し回数を
減らす。batch sizeに比例してaccelerator memoryを使うためライブラリ既定値は1とし、呼び出し側が
実行環境に合わせて1〜8を指定する。batch生成がout-of-memoryになった場合だけ1件ずつ再試行する。
モデルcacheも1件に限定し、`basic`と`speech`の両方（合計約12.36 GB）を同時常駐させない。

## 入力のサンプルレートを保つ

modelは48 kHz固定で、24 kHzより上を生成する能力を持たない。96 kHz入力は入口で48 kHzへ落とされ、
出力も48 kHzになるため、hi-res素材を渡すと**形式そのものが失われる**。`restore_high_rate`は
48 kHzの復元結果を元のrateへ戻し、元のsample数へ揃え、24 kHz超には元音源の中身をSTFT上で差し戻す。低域で既に
行っている置換を上端へ適用しただけで、生成は一切行わない。

実測では、96 kHz/24bitのCC0ピアノ録音でも24 kHz超は-91 dBのフラットなノイズフロアだけで、
楽音は入っていなかった（20 kHz以上が平坦、最小値は33.8 kHz）。したがってこの機能の価値は
音質向上ではなく**入力形式と元音源が実際に持っていた内容の保全**にある。

既存の`super_resolution`系の戻り値と48 kHz契約は変えず、opt-inの別関数と`--preserve_input_rate`
として足した。出荷済みの呼び出し側が黙って壊れることを避けるためである。
