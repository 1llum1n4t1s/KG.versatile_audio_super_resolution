# 推論の計算量とメモリの最適化

## NVIDIA CUDAだけSDPAを使う

既定モデルの`CrossAttention`は、NVIDIA CUDAではPyTorchのscaled dot product attentionを使い、
対応するfused kernelへ委ねる。ROCm、CPU、MPSは従来の明示的なattention計算を維持する。
ROCmで同じ置換を行うと推論が遅くなる環境があるため一律には適用せず、DDIM steps、CFG、
FP32、maskの意味は変更しない。maskは有限値の加算biasへ変換し、全keyがmaskされた場合も
従来と同じ結果を保つ。

## DDIMの共通コアをdevice非依存で最適化する

通常のDDIM推論では、条件付き・無条件のCFG分岐をbatch軸へ連結し、1ステップにつき1回の
U-Net forwardで計算してから分離する。内部batchとactivationの増加を抑えるため、公開pipelineの
batch sizeが2以下の場合だけ融合し、条件構造を安全に連結できない場合は従来の2回実行へ戻す。
この経路はCPU、CUDA、ROCmで共通であり、GPU名やbackend名による分岐を持たない。

同じmodel、device、steps、eta、scheduleに対するDDIM係数はmodelに1件だけcacheし、変更時は
cache keyで再生成する。timestep行と係数viewもsampling開始時にまとめ、stepごとの小tensor生成を
避ける。公開pipelineは利用しないintermediate latentを保持しない一方、`DDIMSampler`を直接呼ぶ
既存利用者向けの既定値はintermediate返却と逐次CFGを維持する。融合ではkernelの計算順序による
微小な丸め差が生じ得るため、固定seedの有限値、波形相関、高域スペクトル、peak memoryを実機で
確認してから配布物へ採用する。

## 条件stageのVAEをfirst stageと共有する

AudioSRは低域melをVAEでencodeしたものを条件に使うため、設定上はVAEを2つ持つ。配布済み
checkpointではこの2つが完全に同じ506 tensor（各1.542 GiB）で、片方は生成にも復元にも寄与しない
まま構築・device転送・常駐だけしていた。1つのmoduleを両方の名前から参照させ、redundantな
checkpoint keyはmodel構築前に解放する。

共有の判断は**設定ではなくcheckpointの中身**で行う。設定が同型でも別々に学習されたcheckpointは
あり得るので、`torch.equal`で全tensorの一致を確認できたときだけ共有し、一致しなければ従来どおり
2つ構築する。この判断のためにcheckpoint読み込みをmodel構築より前へ移した。

なお`clap.*`（507 tensor、0.746 GiB）はcheckpointに含まれるが、SR経路のcond_stage_configに
CLAPが無いため`strict=False`で捨てられており、runtimeには元から載っていない。

## 生成に使わないfirst stage encodeを実行しない

super-resolutionの生成はnoiseから始まり、networkへ入るのは条件latentだけである。対象
spectrogramのlatentはshapeの参照にしか使われていなかったため、encoder forwardを1回分削る。
shapeは条件latentから取る。既定構成のlatent shapeは`[B, 16, 128, 32]`で、
統合コードは`get_input(...)`を通じて条件とdeviceを揃える。生成では
`return_first_stage_encode=False`を使い、対象latentを実際に使う経路だけ`True`にする。
条件側は同一構成のautoencoderが同じ寸法のspectrogramを符号化する
ので、batch数と時間長は一致する。step数を減らすほど固定costの比率が上がるため、この削減の
効果はstep数が小さい構成ほど大きい。

## 低域置換をbatchでdevice上に保つ

低域置換はitemごとにlibrosaのSTFT/ISTFTをCPUで回していた。生成波形をtensorのまま保持し、
batch全体を1回の`torch.stft`/`torch.istft`で処理する。cutoff探索はcumulative energyの
prefix長から求め、走査loopを持たない。crossover binとlevel合わせのgain、その上下限は
変更していない。CPUとGPUのどちらが速いかは機種構成に依存するため、採用値は
`tools/benchmark_samplers.py`の実測で決める。

## 実測で分かった律速（Radeon 760M、10秒モノラル）

1回の`generate_batch`の内訳は、vocoderが129.8秒で82%、samplingが28.0秒で17%、VAE decodeが1.6秒、
条件encodeが1.0秒、低域置換が0.01秒だった。step数を100から20へ減らしても総時間は187秒から147秒に
しか下がらない。この構成ではsamplerの改善余地よりvocoderのほうが大きい。CPUとGPUの相対性能で比率は
変わるため、他機種では再測定が要る。
