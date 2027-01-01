# samplerとtimestep spacing

## samplerを名前で選び、DDIMのalpha列を共有する

`ddim_eta=1.0`の既定はancestral samplingであり、少ないstepでは品質が落ちる。stepと品質の
trade-offを実測できるようにするため、samplerを`ddim` / `dpmpp2m` / `ddpm`から名前で選ぶ。
`ddim`と`use_plms`のflag対は残さず1つの名前へ統合し、tri-stateの分岐を作らない。

PLMSは削除した。公開pipeline、CLI、Gradioのどこからも到達できず、`register_buffer`が
`cuda`を直書きしていたためCPU・ROCm・MPSでは構築時に失敗する状態だった。線形多段法としての
役割はDPM-Solver++が上位互換で置き換える。

`dpmpp2m`は`DDIMSampler`のschedule構築とCFG分岐をそのまま継承し、`ddim_alphas`と
`ddim_alphas_prev`が定めるnoise levelを同じ順序で辿る。したがって同じstep数なら network
評価回数も終端SNRも`ddim`と一致し、違いは更新式だけになる。1次に落とすと`ddim_eta=0.0`の
DDIMと代数的に一致するため、実checkpointなしでも数値でsampler実装を検証できる。

`ddpm`は指定step数を使わず、`ddim`の更新式を全1000 step・`ddim_eta=1.0`・`trailing`で辿る。この条件の
DDIMはt=0の最終更新を除いて学習scheduleのancestral samplingと一致し、終端は`ddim`と同じ扱いになる。
v予測とCFGの分岐を別に持たない。

## timestep spacingを選べるようにし、既定は変えない

`uniform`はstep数が2以上で学習schedule（1000）を割り切るとき、最ノイズtimestepへ到達しない。1 stepは
途中から始めると純noiseがほぼそのまま残るため、どのspacingでも最ノイズtimestepを使う。
20 stepならt=951止まりで、そこは`alphas_cumprod`が5.6e-3、つまり信号成分が√で7.5%残る点である。
sampling自体は純noiseから始まるので、この差はsamplerが説明できない誤差として残る。step数が
多ければ吸収されるが、少ないと残る。割り切れないstep数はlinspace分岐に落ちてt=999から始まるため、
同じ`uniform`指定でもstep数によって挙動が質的に変わっていた。

`trailing`はstep数によらずt=999から始める。20/21/25/26 stepを並べると割り切れるstep数だけが
悪化する交互パターンになり、原因がsamplerではなくspacingにあることが確認できる。

Radeon 760Mで、96 kHz/24bitのCC0ピアノ録音を4 kHzへ帯域制限したreferenceに対する実測
（判定帯域4.0–14.8 kHz、劣化入力のlsdは3.189）:

| 構成 | 秒 | lsd | band_energy |
| --- | ---: | ---: | ---: |
| `ddim` / 20 / `eta0` / `trailing` | 145 | **1.498** | 45.2 |
| `ddim` / 12 / `eta0` / `trailing` | 143 | 1.499 | 42.0 |
| `dpmpp2m` / 20 / `trailing` | 144 | 1.509 | 45.7 |
| `ddim` / 50 / `eta1` / `trailing` | 172 | 1.546 | 95.3 |
| `ddim` / 50 / `eta1` / `uniform`（既定） | 169 | 1.633 | 103.3 |
| `ddim` / 20 / `eta0` / `uniform` | 145 | 3.270 | 48.8 |

`uniform`の20 stepは劣化入力（3.189）にすら負け、reference帯域より上へ撒くエネルギー比が
1262に達する（`trailing`はほぼ0）。t=951の時点で残っている7.5%の信号成分をノイズとして
扱った結果が、そのまま可聴帯域外のゴミとして出ている。step数を50から12へ下げても品質は
落ちない（1.499）ので、**step削減は`trailing`とセットでのみ成立する**。

## 素材依存の差は既定の変更根拠にしない

既定を`uniform`のままにしたのは、出荷済みの挙動を維持する不変条件があることに加えて、
**50 stepでの`trailing`優位が素材をまたいで再現しなかった**ことによる。ピアノでは1.633→1.546と
良くなるが、speechでは1.968→2.130と逆へ振れる。speech側のrunは全構成が劣化入力（1.968）に
勝てておらず順位自体が成立していないので、これは「`trailing`が悪い」証拠ではない。だが
「良い」証拠でもない。

さらに交絡がある。両referenceとも、生成エネルギーが最大の構成がLSD最下位になっている。
modelが+20 dB過剰生成している以上「生成量が少ないほど良い」は妥当だが、「`trailing`だから
良い」と「過剰生成が少ないから良い」を今の測定では分離できていない。

したがって、**ある素材で上がり別の素材で下がるような差は採用しない**。既定は変えず、
`trailing`が一般に優れているという主張もしない。

一方、step数が1000を割り切るときの`trailing`は素材依存ではない。純noiseからsamplingするのに
schedule側が信号の残る点から始まるという不整合は、どの素材でも同じように成立する欠陥であり、
測定の強さが違う。低step構成では`trailing`を使う。

なお`band_energy`が1.0ならreferenceと同エネルギーだが、既定は103、つまりlevel合わせ後で
+20 dB過剰である。この素材に対してmodelは「復元」ではなく「明るく」している。LSDが改善するのは
log距離が「何も無い」を「多すぎる」より重く罰するためで、step数を下げるほど過剰量も減る
（103→42）。
