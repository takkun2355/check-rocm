# check-rocm

Radeon 780M (`gfx1103`)向けのWindows ROCm/HIP診断ツールです。RustのCLIとHIP/C++検査部を同じ実行ファイルにまとめています。起動用ファイルを実行すれば、必要なコンパイルから診断の開始まで進みます。

## 起動方法

Rust/Cargoと、`C:\ROCm-Test\.venv` にあるROCm SDKおよび`hipcc`が必要です。

```powershell
cd C:\Users\takku\Documents\bots\unkoman_bot\check-rocm
.\run.bat
```

`run.bat`がRustとHIP/C++部分をリリース設定でビルドして起動します。起動後に実行モードを選びます。モードを引数で指定することもできます。

```powershell
.\run.bat --heavy
.\run.bat --normal
.\run.bat --light
```

| モード | 実行項目 | 用途 |
|---|---:|---|
| 重い | 75 | 追加の演算、転送、メモリ経路も含む全検査 |
| 通常 | 50 | 基本検査と上限付きベンチマーク |
| 軽い | 25 | 起動、基本機能、短い計算の確認 |

引数なしで対話入力できる端末から起動すると選択メニューを表示します。非対話実行では通常モードを使います。各検査が失敗または非対応でも、選んだモードの残りを続けます。結果表示後は何かキーを押すまで画面を閉じません。

進行表示には進行バー、区分と現在の検査名、経過時間、完了済み検査の実測ペースから更新する残り予想時間を表示します。レポートは`reports`にJSONとMarkdownで保存します。軽い版は未実行の50項目、通常版は未実行の25項目も`UNRUN`としてレポートに残します。

## 検査内容

| 区分 | 主な確認 |
|---|---|
| Environment | Windows/x64、Rust/Cargo、Python仮想環境、ROCmパッケージ、hipcc |
| GPU / Runtime | HIPデバイス列挙、GPU名、gfx1103、実行制限、`hipInfo`、runtime/driver API |
| Memory | HIP可視メモリ、小容量および64MiBの確保・転送、allocation cycle、managed memory、async/pinned、2D/3D転送、ホストページ登録、境界・パターン確認、段階的な16/32/64MiB確保 |
| Compute / Precision | FP32加算・積・sqrt・FMA・集約、FP16/BF16/FP64、32/64-bit演算とatomic、workgroup共有メモリ |
| Parallel Features | wave shuffle、grid-stride、複数stream、event依存、32/64/256/1024スレッドの起動 |
| Performance | 上限付きD2D/H2D/D2H帯域、FP32 FMA、kernel launch latency |
| ROCm Libraries | hipBLAS/rocBLAS/FFT/Sparse/Solver/Random系DLLのロードとAPIシンボル |
| AI Inference | Windows AIライブラリ対応、Python推論パッケージ、llama.cpp HIPデバイス、任意のローカル推論 |

重い版では、一種類の検査をそのまま繰り返すのではなく、2D/3D転送、ページ登録、演算方式、workgroup規模、別方向の転送ベンチマークなど別の経路を検査します。メモリ負荷は16MiB、32MiB、64MiBの順に進め、1項目あたりのピークを128MiB以内に抑えます。全RAM/全GPUメモリの確保、長時間ストレス、無期限ループは行いません。

## 判定とスコア

各項目を`PASS`、`FAIL`、`UNSUPPORTED`、`N/A`、`UNRUN`で記録します。PASSを1点、FAILとUNSUPPORTEDを0点とし、N/AとUNRUNは分母から外します。区分内のPASS率を区分の重みで平均し、BAD/FAIR/GOOD/EXCELLENT/PERFECTの5段階で評価します。

| 区分 | 重み |
|---|---:|
| Environment | 10% |
| GPU / Runtime | 20% |
| Memory | 15% |
| Compute / Precision | 15% |
| Parallel Features | 10% |
| Performance | 10% |
| ROCm Libraries | 10% |
| AI Inference | 10% |

境界はBADが40未満、FAIRが40以上60未満、GOODが60以上75未満、EXCELLENTが75以上95未満、PERFECTが95以上です。対象がない区分は総合点から除外します。

## AI推論とHIPの限界

ローカルのllama.cpp CLIとGGUFモデルがある場合は`--model`で最大2GiBのモデルを指定できます。最大8トークン、120秒で打ち切り、モデルのダウンロードはしません。llama.cpp CLIがなければ`N/A`として記録します。

HIPで確かめられるのはデバイス列挙、メモリ転送、一部カーネル、stream/event、選んだライブラリのロードとシンボルです。すべてのAPIやモデル、フレームワークの互換性までは証明しません。Radeon 780Mは統合GPUのため、`hipMemGetInfo`は専用VRAMではなく、その時点でHIPから見える共有メモリを報告します。HIPだけでは信頼できる温度・電力テレメトリーも取得しません。

AMDのWindows HIP SDK対応表ではHIPコンパイラーと一部数値ライブラリが提供対象ですが、MIOpen、MIGraphX、AIフレームワークは提供対象外です。そのため未導入の推論スタックはインストールせず、現在の有無と互換性の範囲を報告します。

## 参考資料

- [AMD ROCm 10.2.0 GPU specifications](https://rocm.docs.amd.com/en/docs-10.2.0/reference/gpu-specs.html)
- [AMD HIP SDK for Windows: supported components](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/conceptual/component-support.html)
- [AMD ROCm 10.2.0 compatibility matrix](https://rocm.docs.amd.com/en/docs-10.2.0/compatibility/compatibility-matrix.html)
