# check-rocm

Radeon 780M (`gfx1103`)向けのWindows ROCm/HIP診断ツールです。RustのCLIとHIP/C++検査部を同じ実行ファイルにまとめています。起動用ファイルを実行すれば、必要なコンパイルから診断の開始まで進みます。
もしかしたら他のやつでもできるかもしれません。
releaseのexeだけでも起動できます。（たぶん）

## 起動方法

Rust/Cargoと、ROCm SDKおよび`hipcc`が必要です。

```powershell
cd C:\Users\takku\Documents\bots\unkoman_bot\check-rocm
.\run.bat
```

`run.bat`がRustとHIP/C++部分をリリース設定でビルドして起動します。引数なしなら102項目すべてを実行します。65項目または35項目に絞る場合だけ、モードを引数で指定できます。

```powershell
.\run.bat --heavy
.\run.bat --normal
.\run.bat --light
```

| モード | 実行項目 | 用途 |
|---|---:|---|
| 既定（全検査） | 102 | すべての検査、追加の演算、転送、API確認を含む |
| 通常 (`--normal`) | 65 | 基本検査と上限付きベンチマーク |
| 軽い | 35 | 起動、基本機能、複数の短い計算経路を確認 |

`--light`で軽い検査を指定できます。起動時の選択メニューはありません。検査が失敗または非対応でも、残りの検査を続けます。

実行中は同じ画面を更新し、オレンジ色の経過時間と予想残り時間、現在の区分と検査名、処理内容、緑と灰色の進行バー、完了検査の最新14件を表示します。完了するたびに一覧が更新され、古い検査は押し出されます。終了時は実行対象の完了数と評価の要約だけを表示し、検査の全件一覧は通常画面に出しません。終了待ちで`l`を入力すると「全検証結果」と開始から終了までの全ログが表示され、そのあと何かキーを押すと終了します。`l`以外のキーなら、全件一覧とログを表示せず終了します。レポートは`reports`にJSONとMarkdownで保存します。軽い版は未実行の67項目、通常版は未実行の37項目も`UNRUN`としてレポートに残します。

## 検査内容

| 区分 | 主な確認 |
|---|---|
| Environment | Windows/x64、Rust/Cargo、Python仮想環境、ROCmパッケージ、hipcc |
| System Resources | Windows物理メモリの合計/空きスナップショット、利用可能なCPUワーカー数 |
| GPU / Runtime | HIPデバイス列挙、GPU名、gfx1103、実行制限、`hipInfo`、runtime/driver API |
| Compatibility | HIP helperのビルド、Windows HIP AIスタック対応、llama.cpp HIPバックエンド |
| Memory | HIP可視メモリ、モードに応じた確保・転送、allocation cycle、managed memory、async/pinned、2D/3D転送、ホストページ登録、境界・パターン確認、16/32/64MiBの段階的な確保 |
| Compute / Precision | FP32加算・積・sqrt・FMA・集約、FP16/BF16/FP64、32/64-bit演算とatomic、workgroup共有メモリ |
| Parallel Features | wave shuffle、grid-stride、複数stream、event依存、32/256/1024スレッドの起動 |
| Performance | 上限付きD2D/H2D/D2H帯域、FP32 FMA、kernel launch latency |
| ROCm Libraries | hipBLAS/rocBLAS/FFT/Sparse/Solver/Random系DLLのロードとAPIシンボル |
| AI Inference | Python推論パッケージ、任意のローカル推論 |

各モードで計算要素数や反復数を増やします。HIP負荷倍率は軽い2倍、通常4倍、重い8倍です。重い版では一種類を同じ形で繰り返さず、2D/3D転送、ページ登録、異なる演算方式、workgroup規模、転送方向など別の経路も検査します。ROCmライブラリはDLLのロードだけでなく、各ライブラリの別APIシンボルも確認します。通常のメモリ整合性検査ではGPUバッファ合計を最大64MiBに抑え、混合サイズ検査では16+32+64MiBのバッファを同時に確保します（112MiB、1検査128MiB上限）。全RAM/全GPUメモリの確保や無期限のストレスは行いません。ベンチマークも16MiB単位の有限回数で実行します。実際の所要時間はGPU/ドライバーや同時使用状況により変わります。

## 判定とスコア

各項目を`PASS`、`FAIL`、`UNSUPPORTED`、`N/A`、`UNRUN`で記録します。PASSを1点、FAILとUNSUPPORTEDを0点とし、N/AとUNRUNは分母から外します。区分内のPASS率を区分の重みで平均し、BAD/FAIR/GOOD/EXCELLENT/PERFECTの5段階で評価します。

| 区分 | 重み |
|---|---:|
| Environment | 9% |
| System Resources | 5% |
| GPU / Runtime | 18% |
| Compatibility | 8% |
| Memory | 15% |
| Compute / Precision | 15% |
| Parallel Features | 10% |
| Performance | 8% |
| ROCm Libraries | 7% |
| AI Inference | 5% |

境界はBADが40未満、FAIRが40以上60未満、GOODが60以上75未満、EXCELLENTが75以上95未満、PERFECTが95以上です。対象がない区分は総合点から除外します。

## AI推論とHIPの限界

ローカルのllama.cpp CLIとGGUFモデルがある場合は`--model`で最大2GiBのモデルを指定できます。最大8トークン、120秒で打ち切り、モデルのダウンロードはしません。llama.cpp CLIがなければ`N/A`として記録します。

HIPで確かめられるのはデバイス列挙、メモリ転送、一部カーネル、stream/event、選んだライブラリのロードとシンボルです。すべてのAPIやモデル、フレームワークの互換性までは証明しません。Radeon 780Mは統合GPUのため、`hipMemGetInfo`は専用VRAMではなく、その時点でHIPから見える共有メモリを報告します。HIPだけでは信頼できる温度・電力テレメトリーも取得しません。

AMDのWindows HIP SDK対応表ではHIPコンパイラーと一部数値ライブラリが提供対象ですが、MIOpen、MIGraphX、AIフレームワークは提供対象外です。そのため未導入の推論スタックはインストールせず、現在の有無と互換性の範囲を報告します。

## 参考資料

- [AMD ROCm 10.2.0 GPU specifications](https://rocm.docs.amd.com/en/docs-10.2.0/reference/gpu-specs.html)
- [AMD HIP SDK for Windows: supported components](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/conceptual/component-support.html)
- [AMD ROCm 10.2.0 compatibility matrix](https://rocm.docs.amd.com/en/docs-10.2.0/compatibility/compatibility-matrix.html)
