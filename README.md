# CM_MLMM_FIRES

コリスミ酸ムターゼ（*B. subtilis* CM、PDB 2CHT）の Claisen 転位を、UMA + OpenMM の ML/MM 分子動力学で調べる例です。OPES / WT-MetaD で反応経路と自由エネルギーを推定し、必要に応じて経路上の umbrella sampling（US）と WHAM で検証します。

対象環境は **Linux x86_64、NVIDIA RTX 5060 Ti（16 GB）、CUDA 12.8 対応ドライバ**です。既定の ML 領域は基質・ポケットの側鎖・水で、FIRES により ML の水と周囲の水の入れ替わりを抑えます。

> **結果の解釈**: 生成物領域を訪れていない計算から、生成物の安定性や信頼できる反応障壁は決められません。訪問・往復、サンプルの重なり、収束と構造を確認してください。壁がある場合、その壁は推定にも影響します。

## 環境構築

```bash
bash scripts/setup_env.sh                # uv と環境を準備し、動作確認
bash scripts/setup_env.sh --plumm-cuda   # 任意: PLUMM の CUDA カーネルもビルド
uv run hf auth login                     # UMA のアクセス承認後にログイン
uv run python scripts/check_env.py        # 環境を再確認
```

事前に [UMA のモデルページ](https://huggingface.co/facebook/UMA) でアクセスを申請してください。PLUMM のビルドには C++17 コンパイラが必要です。CUDA カーネルのビルドには CUDA toolkit が必要ですが、省略時も CustomCVForce で動作します。

## 実行

プロジェクトのルートで実行します。

### 動作確認

```bash
# CPU と toy モデルで処理の流れを確認（物理的な結果ではない）
uv run python cm/explore_cm.py --config configs/cm_explore.toml --config configs/toy.toml --env enzyme --path-us
uv run python cm/run_cm.py --config configs/cm_fires.toml --config configs/toy.toml

# GPU の速度と時間刻みを確認
uv run python scripts/benchmark.py --config configs/cm_fires.toml --env enzyme
```

### OPES と経路 US

```bash
# 酵素中と水中で OPES を実行
mkdir -p results/cm_explore
nohup uv run python cm/explore_cm.py --config configs/cm_explore.toml > results/cm_explore/nohup.out 2>&1 &

# オプション: OPES の後に経路 US を実行
uv run python cm/path_us.py --config results/cm_explore/config_used.toml
# または、OPES に続けて実行
uv run python cm/explore_cm.py --config configs/cm_explore.toml --path-us

# MetaD に変更 / 保存済みデータから経路を再解析
uv run python cm/explore_cm.py --config configs/cm_explore.toml --method metad
uv run python cm/explore_cm.py --config results/cm_explore/config_used.toml --analyze-only --path-method reactive

# 別法: 距離差 xi の 1 次元 US と WHAM の再解析
mkdir -p results/cm_fires
nohup uv run python cm/run_cm.py --config configs/cm_fires.toml > results/cm_fires/nohup.out 2>&1 &
uv run python cm/run_cm.py --config configs/cm_fires.toml --analyze-only
```

既定では生成物に入ると探索を停止します（`stop_at = "P"`）。`stop_at = "none"` にすれば設定時間まで続きますが、往復や収束が保証されるわけではありません。設定の優先順位は、既定値 < 後に指定した `--config` < `--set` < 個別のコマンドラインオプションです。使用した設定は出力先の `config_used.toml` に保存されます。

### 静電 embedding（EMLE）

初回のみ `uv sync --group emle` で依存関係を追加します。以下は酵素中で距離差 q = d(C3–O7) − d(C1–C9) に OPES をかける例です。既存の結果を上書きしないよう、実行ごとに出力先を変えてください。

```bash
out=results/emle_opes_1d_new
mkdir -p results
if mkdir "$out" && mkdir "$out/input_copy" &&
   cp -p data/2CHT/2CHT.pdb data/2CHT/protein_H_ph7.pdb data/2CHT/protein_H_ph7.json "$out/input_copy/"; then
  nohup uv run python cm/explore_cm.py \
    --config configs/cm_explore.toml --config configs/emle.toml \
    --config configs/emle_opes_1d_forward_20261216.toml \
    --out "$out" --workdir "$out/input_copy" > "$out/nohup.out" 2>&1 &
else
  echo "出力先または入力を確認してください。計算は開始しません。" >&2
fi
```

この設定は 1000 ps、反応物側の壁 −2.1 Å、生成物側の壁 3.5 Å です。壁は調和拘束で、越えることを完全には禁止しません。`COLVAR` の q は nm 単位です。再重み付けは OPES バイアスのみで行うため、得られるのは壁がある系の FES です。未訪問領域は復元できず、q だけでは反応構造を同定できません。

EMLE は link atom に対応しないため、既定の ML 領域は基質のみです。MM 点電荷との相互作用にカットオフを使うため、セル幅に関する警告にも注意してください。

### 中断後の再開

GPU エラー時は既定で最大 3 回、自動的に新しいプロセスから再開します。手動で再開する場合は、**元の実行と同じ設定・入力**に `--resume` を付けます。

```bash
nohup uv run python cm/explore_cm.py --config configs/cm_explore.toml --resume >> results/cm_explore/nohup.out 2>&1 &
```

OPES / MetaD はチェックポイントから再開し、再開後の軌跡は別ファイルに保存されます。再開前の全原子スナップショットは引き継がれません。経路 US の途中で中断した場合は、OPES をやり直さず US を最初から実行します。

## CV と経路

既定の CV は、切れる C3–O7 と生成する C1–C9 の 2 距離です。CV を変更する場合は反応物 R と生成物 P の basin も指定します。

```bash
uv run python cm/explore_cm.py --config configs/cm_explore.toml --out results/cm_explore_xi \
  --cv "xi=combo:C3-O7*1,C1-C9*-1;lo=-2.5;hi=2.5;wall_lo=-2.2;wall_hi=2.2" \
  --basin "R=xi:-2.5,-1.0" "P=xi:1.0,2.5"
```

`--cv` は距離（`distance`）、距離の線形結合（`combo`）、H 配位数（`coordination`）、プロトン移動（`pt`）を指定できます。範囲、壁、カーネル幅などは設定ファイルでも変更できます。

- **FES**: OPES の `opes.bias` で再重み付けします。壁のエネルギーは取り除きません。
- **経路**: 既定の `string` は反応軌跡を初期値に FES 上の経路を求め、条件を満たさない場合は `reactive` に戻ります。反応軌跡がない場合は直線経路を使います。
- **経路 US**: 経路に沿って窓を並べ、WHAM で自由エネルギーを推定します。生成物の谷で打ち切り、重なりの不足する区間には追加の窓を置きます。残った隙間は `summary.json` の `gaps_s` に記録され、隙間の両側の相対的な高さは決まりません。
- **失敗した窓**: 異常を検出すると時間刻みを半分にして再試行し、失敗が続く場合は計算を打ち切って、それまでの窓で WHAM を行います。

## 結果・解析

| 出力 | 内容 |
|---|---|
| `summary.json` | 環境ごとの障壁・反応自由エネルギーなど |
| `<env>/path.json`, `path_profile.png` | 経路と FES / 経路上の自由エネルギー |
| `<env>/fes.npz`, `explore_opes/` | FES、COLVAR、KERNELS、軌跡、チェックポイント |
| `<env>/path_seeds.npz`, `path_us/` | 経路 US の初期座標、PMF、窓と診断結果 |
| `<env>/pocket.json`, `fires.json` | ML 領域と FIRES の情報 |

`<env>` は `enzyme` または `water` です。結果は計算途中でも確認できます。

```bash
uv run python scripts/monitor.py results/cm_explore              # 進捗・異常を確認
uv run python scripts/monitor.py results/cm_explore --watch 600  # 10 分ごとに確認
uv run python cm/analyze.py results/cm_explore                   # 診断図
uv run python cm/media.py results/cm_explore                     # 動画・静止画
uv run python cm/media.py results/cm_explore --pymol pymol       # PyMOL 描画も実行

# OPES 結果から ML 領域の経路上のエネルギーを解析（UMA が必要）
uv run python cm/path_energy.py --config results/cm_explore/config_used.toml
uv run python cm/path_energy.py --config results/cm_explore/config_used.toml --pe-method snapshots
```

`analyze.py` と `media.py` は保存済みの結果を読み、GPU を使いません。診断図では basin の訪問、窓の重なり、PMF の時間変化、構造と FIRES の隙間を確認してください。ブートストラップ誤差には環境の遅い緩和は含まれません。`path_energy.py` の ΔE は ML 領域のエネルギー差であり、環境やエントロピーを含む ΔG とは異なります。動画の経路補間は実際の軌跡ではありません。

## 計算条件と注意

- MM は Amber14 / TIP3P-FB、0.15 M NaCl、300 K、1 bar。酵素中と水中を比較します。
- 既定の mechanical embedding では ML 領域は MM 点電荷により分極しません。EMLE との違いに注意してください。
- FIRES は ML の水が外側の水・イオンより中心に近い順序を保ちます。`fires_gap_A` が大きく負になった場合は結果を確認してください。2026-12-13 より前の GPU 計算には、以前の FIRES 実装で MM の水が混入した可能性があります。
- 水の数 `n_waters` は計算条件です。結果が選択に敏感でないか確認してください。側鎖は CA–CB で切り、主鎖は MM に残ります。
- 既定の HMR と 1.5 fs の時間刻みは速度向上のためです。温度上昇や NaN が起きる場合は、時間刻みを下げ、ベンチマークで安定性を確認してください。

## うまくいかないとき

| 症状 | 確認・対処 |
|---|---|
| ML 領域が大きすぎる | `neutral_cutoff` や `n_waters` を調整 |
| `fires_gap_A` が大きく負 | 水の構造を確認し、`fires_k` の変更を検討 |
| NaN・温度の暴走 | `dt` を下げ、`hmr` を見直す |
| US 窓が重ならない | 窓の間隔、バイアス強度、平衡化時間を見直す |
| 生成物に到達しない | CV・壁・バイアス設定と構造を確認。障壁を確定値として扱わない |
| Nitro が無効 | UMA のログでフォールバック理由を確認 |
| CUDA timeout | 自動再開のログ、GPU のウォッチドッグ、直前の温度と CV を確認 |

## 主なファイル

| パス | 用途 |
|---|---|
| `cm/explore_cm.py`, `cm/path_us.py` | OPES / MetaD、経路解析と経路 US |
| `cm/run_cm.py`, `cm/cm_system.py` | 1 次元 US、系の準備 |
| `cm/analyze.py`, `cm/media.py`, `cm/path_energy.py` | 結果の解析・可視化 |
| `src/cm_mlmm/` | ML/MM、FIRES、CV、経路と解析の実装 |
| `configs/` | 計算設定。複数の設定を順番に重ねられる |
| `scripts/` | 環境構築、動作確認、ベンチマーク、監視 |

## 参考

- [UMA / fairchem](https://github.com/facebookresearch/fairchem)、[openmm-ml](https://github.com/openmm/openmm-ml)、[PLUMM](https://github.com/ensemblic-labs/plumm)
- FIRES: Rowley & Roux, *J. Chem. Theory Comput.* 8, 3526 (2012)
- OPES: Invernizzi & Parrinello, *J. Phys. Chem. Lett.* 11, 2731 (2020)
- String 法: E, Ren & Vanden-Eijnden, *J. Chem. Phys.* 126, 164103 (2007); path CV: Branduardi et al., *J. Chem. Phys.* 126, 054103 (2007)
- 2CHT: Chook, Ke & Lipscomb, *PNAS* 90, 8600 (1993)
