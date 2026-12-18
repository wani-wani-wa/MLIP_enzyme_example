# CM_MLMM_FIRES

コリスミ酸ムターゼ (*B. subtilis* CM, PDB 2CHT) の Claisen 転位 (コリスミ酸 → プレフェン酸) を,
**UMA (uma-s-1p2p1, Nitro) + OpenMM の ML/MM MD** で計算する。ML 領域は
**基質 + ポケットのアミノ酸側鎖 + 水 (全電荷 0)** で, ML 領域の水は **FIRES** で外の水と入れ替わらないようにする。
RTX 5060 Ti (16 GB) 1 枚で回せる大きさ・速さにしてある。

**主な目的**: 指定した CV に **OPES / WT-MetaD** (PLUMM) をかけて反応経路を決め, **経路に沿った自由エネルギー** (ΔG‡, ΔG) を出す
(`cm/explore_cm.py`)。決めた経路に沿った umbrella sampling + WHAM はオプション (`--path-us` / `cm/path_us.py`)。
反応座標 xi = d(C3–O7) − d(C1–C9) 1 本の umbrella sampling (`cm/run_cm.py`) も残してある。

```
TS 近傍構造 → 反応物へ steer・平衡化 → OPES / MetaD (CV: d_CO, d_CC) ─→ FES ─→ 経路 (string 法の MFEP) ─→ F(s), ΔG‡
                                         生成物に入ったら止める                    │
                                                                       (オプション) 経路に沿った US + WHAM
```

対象マシン: **NVIDIA RTX 5060 Ti (Blackwell, sm_120) / ドライバ CUDA 12.8 (R570 系) / Linux x86_64**

## 環境構築

```bash
bash scripts/setup_env.sh          # uv を入れて .venv を作り, scripts/check_env.py で動作確認
bash scripts/setup_env.sh --plumm-cuda   # PLUMM (OPES / MetaD) の CUDA カーネルもビルド (CUDA toolkit が必要; 任意)
uv run hf auth login               # UMA の重みは gated (https://huggingface.co/facebook/UMA でアクセス申請)
uv run python scripts/check_env.py # ドライバ / PyTorch / Triton / CuTe / Warp / OpenMM CUDA / UMA (Nitro) / ML/MM
```

依存の固定 (`pyproject.toml`, `uv.lock`):

| パッケージ | 版 | 理由 |
|---|---|---|
| torch | 2.13.0 (cu129) | fairchem 2.26 が torch 2.13 を要求。cu128 ビルドは無いが, cu129 は CUDA 12 のマイナー互換で R570 で動く |
| fairchem-core | 2.26.0 | UMA Nitro が既定 |
| cuda-python | 12.x | 13.x は R580 以上のドライバが必要 |
| warp-lang | 1.20.0 (cu12) | PyPI 版は CUDA 13 ビルド。GitHub Releases の cu12 ビルドを使う |
| openmm[cuda12] / openmmml | 8.6.1 / 1.9 | MD エンジンと ML/MM (UMA を PythonForce で結合) |
| openff-toolkit / openff-nagl / openmmforcefields | 0.19.1 / ≥0.6 / 0.15.1 | 基質の MM パラメータ (Sage + NAGL 電荷) |
| plumm / cvpack | 1.0.0 (git b94d682) / 0.13.0 | OPES / WT-MetaD (dependency group `enhanced`)。PyPI に無いので git の commit を固定し, 実行時と同じ OpenMM のヘッダーに対してビルド (C++17 コンパイラが必要)。CUDA カーネルは `scripts/build_plumm_cuda.sh` (無くても CustomCVForce で動く) |

## 計算を投げる

```bash
# 0) 流れの確認 (GPU・モデル不要, CPU で数分; 数値は無意味)
uv run python cm/explore_cm.py --config configs/cm_explore.toml --config configs/toy.toml --env enzyme --path-us
uv run python cm/run_cm.py --config configs/cm_fires.toml --config configs/toy.toml

# 1) 速度と時間刻みの確認 (RTX 5060 Ti で 10–20 分): UMA 1 回の時間, ns/日, NVE のエネルギーのずれ
uv run python scripts/benchmark.py --config configs/cm_fires.toml --env enzyme
# (任意) 1 ステップのどこに時間がかかるか: UMA の内訳, GPU が実際に計算している割合, Nitro / CUDA graph
uv run python scripts/profile_uma.py --config configs/cm_explore.toml --env enzyme

# 2) 本番: OPES で反応経路と経路に沿った自由エネルギー (酵素中 + 水中)
mkdir -p results/cm_explore
nohup uv run python cm/explore_cm.py --config configs/cm_explore.toml > results/cm_explore/nohup.out 2>&1 &
#    MetaD にする / CV を変える
uv run python cm/explore_cm.py --config configs/cm_explore.toml --method metad
uv run python cm/explore_cm.py --config configs/cm_explore.toml --out results/cm_explore_xi \
    --cv "xi=combo:C3-O7*1,C1-C9*-1;lo=-2.5;hi=2.5;wall_lo=-2.2;wall_hi=2.2" --basin "R=xi:-2.5,-1.0" "P=xi:1.0,2.5"
#    静電 embedding (EMLE) 版: ML 領域は基質だけ (側鎖と水は MM)。先に uv sync --group emle
uv run python cm/explore_cm.py --config configs/cm_explore.toml --config configs/emle.toml
uv run python cm/explore_cm.py --config configs/cm_explore.toml --config configs/emle.toml \
    --set embedding=mechanical --out results/cm_explore_emle_mech        # 同じ ML 領域の mechanical (比較用)
#    経路と F(s) だけ作り直す (経路の決め方・管の太さを変える)
uv run python cm/explore_cm.py --config results/cm_explore/config_used.toml --analyze-only --path-method reactive

# 3) (オプション) 決めた経路に沿った umbrella sampling + WHAM
uv run python cm/path_us.py --config results/cm_explore/config_used.toml            # 後から別に
uv run python cm/explore_cm.py --config configs/cm_explore.toml --path-us           # OPES に続けて同じプロセスで

# 4) (事後解析) 経路に沿ったポテンシャルエネルギー ΔE と状態 (R / TS / P) の構造式 — OPES の結果だけを読む
uv run python cm/path_energy.py --config results/cm_explore/config_used.toml                  # adiabatic mapping
uv run python cm/path_energy.py --config results/cm_explore/config_used.toml --pe-method snapshots

# (別法) xi 1 本の umbrella sampling (34 窓 × 12 ps × 2 環境)
nohup uv run python cm/run_cm.py --config configs/cm_fires.toml > results/cm_fires/nohup.out 2>&1 &
uv run python cm/run_cm.py --config configs/cm_fires.toml --analyze-only               # WHAM だけやり直す
```

### EMLE の 1 次元距離差 OPES (酵素)

初回は環境構築後に `uv sync --group emle` で EMLE を入れる。プロジェクトのルートから, 新しい出力先を指定して投げる:

```bash
# 既存の結果とは異なる名前にする (既存ディレクトリなら mkdir が失敗して停止)
out=results/emle_opes_1d_new
mkdir -p results
if mkdir "$out" && mkdir "$out/input_copy" &&
   cp -p data/2CHT/2CHT.pdb data/2CHT/protein_H_ph7.pdb data/2CHT/protein_H_ph7.json "$out/input_copy/"; then
  nohup uv run python cm/explore_cm.py \
    --config configs/cm_explore.toml --config configs/emle.toml \
    --config configs/emle_opes_1d_forward_20261216.toml \
    --out "$out" --workdir "$out/input_copy" > "$out/nohup.out" 2>&1 &
else
  echo "出力先が既に存在するか、入力の準備に失敗しました。計算は開始しません。" >&2
fi
```

入力コピーには準備済みの 3 ファイルが必要。無ければ先に通常の系準備で作成する。設定ファイルは後に指定したものが優先され,
`--out` と `--workdir` は最後の設定ファイルの固定パスを上書きする。再実行時は両方を新しいディレクトリにする。
進捗は `<out>/run.log` と `<out>/enzyme/progress.json`, CV の時系列は `<out>/enzyme/explore_opes/COLVAR` を参照する。

この設定の CV は **q = d(C3–O7) − d(C1–C9)** (Å): 反応物側が負, 生成物側が正。`q` は反応物準備用の
`xi` と名前が衝突しないように付けている。OPES 中は下壁 −2.1 Å, 上壁 3.5 Å, `wall_k = 500` kJ/mol/Å²,
R = [−2.1, −1.0] Å, P = [1.0, 3.5] Å。壁は調和壁で, 範囲外への移動を抑えるが完全には禁止しない。
酵素のみ, 1000 ps, `barrier = 120` kJ/mol, `stop_at = "none"`, 経路 US 無しで実行する。
`COLVAR` の q は OpenMM 内部単位の nm なので, Å で見るには 10 倍する。

壁は反応物側の分布を切るため障壁の推定にも影響しうる。再重み付けは OPES のバイアスだけで行い (壁は入れない),
未訪問領域は復元できず, 1 次元 CV の値だけでは反応構造の同定も保証されない。生成物到達・往復,
再重み付けの有効サンプル数と時間に対する収束を確認し, 値を暫定的な推定として扱う。

途中で止まったとき (GPU のエラーなど):

```bash
# 既定で, GPU のエラー (CUDA, NaN など) で落ちたら新しいプロセスで --resume を付けて 3 回まで自動で続ける
#   (CUDA のエラーの後はそのプロセスでは続けられないので, プロセスごとやり直す)
#   OPES / MetaD は --checkpoint-ps (既定 5 ps) ごとのチェックポイントから, まだなければ平衡化した状態から
#   (prepared_state.xml), 終わった環境は飛ばす。自動の再開をしないなら --retries 0
# 手で続けるときは同じコマンドに --resume
nohup uv run python cm/explore_cm.py --config configs/cm_explore.toml --resume >> results/cm_explore/nohup.out 2>&1 &
```

- 再開は同じ設定・同じ入力で系を作り直し (イオンの置き場所の乱数は固定), PLUMM が System のハッシュで同じことを確かめる。
  設定を変えたら `--resume` は使えない (エラーで止まる)。
- 再開した後の軌跡と MD ログは `explore_r1.xtc`, `explore_r1_md.csv` ... と別のファイル。`COLVAR` と `KERNELS` は
  チェックポイントの時点に切り詰めて続きを書く (時刻はつながる)。`run.json` の `resumes` に再開の記録。
- 再開の前の全原子のスナップショット (経路 US の開始構造) はメモリにしか無いので引き継がない (再開の後のものだけ)。
- 経路 US (`--path-us`) の途中で落ちたときは, 経路 US を最初からやり直す (OPES はやり直さない)。

結果 (`results/cm_explore/`):

| ファイル | 中身 |
|---|---|
| `summary.json` | 環境ごとの ΔG‡ / ΔG (経路), FES の鞍点からの ΔG‡, 酵素 − 水の ΔΔG‡, 実験値 |
| `<env>/path_profile.png`, `.csv` | 左: FES と経路 (反応した軌跡, string 法の MFEP, TS), 右: 経路に沿った自由エネルギー F(s) |
| `<env>/path.json` | 経路 (CV 空間の点), CV の定義, 経路の作り方 |
| `<env>/fes.npz` | FES (kcal/mol) と軸 |
| `<env>/explore_opes/` | PLUMM の出力 (COLVAR, KERNELS, run.json), `explore_md.csv`, ML 領域の構造 (`ml_snapshots.xyz`), 再開用の `checkpoint_*.zip` と `resume.json` |
| `<env>/prepared_state.xml`, `signature.json` | 平衡化した状態 (再開で平衡化を飛ばす), 系の署名 |
| `<env>/path_seeds.npz` | 経路の各点に近い全原子の座標 (経路 US の開始構造) |
| `<env>/path_energy/` | (事後解析 `cm/path_energy.py`) `path_energy.png` (反応の進度に沿った ΔE, CV, 状態の構造式), `path_energy.csv` / `.json` (ΔE‡, ΔE, 状態), `path_nodes.xyz` (最小化した ML 領域), `state_*.svg` |
| `<env>/path_us/` | (オプション) 経路 US: `path_pmf.png` (WHAM の PMF と OPES の F(s)), `summary.json`, 窓ごとの s と CV |
| `<env>/pocket.json`, `fires.json` | 選ばれた側鎖・水・電荷, FIRES の隙間の推移 |

`results/cm_fires/` (xi の umbrella sampling): `summary.json`, `pmf.png`, `<env>/us_w###.npy` (窓ごとの xi)。

### CV と basin の書き方

```
--cv "名前=種類:原子[;キー=値 ...]" ...     (1–3 本)
  d_CO=distance:C3,O7;lo=1.0;hi=4.5;wall_hi=4.0     距離 (Å)。原子は基質の原子名, または 鎖:残基番号:原子名 (A:78:OE1)
  xi=combo:C3-O7*1,C1-C9*-1                         距離の線形結合 (Å)
  nH=coordination:O7;pool_A=5                       H 配位数 (ML 領域の極性 H について; 無次元)
  pt=pt:A:78:OE1>O7                                 プロトン移動 Σ n_H(受け手) − n_H(供与体)
  キー: sigma, sigma_min (OPES のカーネル幅), lo / hi (格子), wall_lo / wall_hi / wall_k (壁), r0 / p, pool_A
--basin "R=cv:lo,hi;cv:lo,hi" "P=..."        反応物 R と生成物 P の箱 (CV を変えたら必ず与える)
```

既定 (`configs/cm_explore.toml`): `d_CO` (C3–O7, 切れる) と `d_CC` (C1–C9, できる) の 2 次元。
R = d_CO 1.0–1.8 & d_CC 2.4–5.5, P = d_CO 2.4–4.5 & d_CC 1.0–1.8。d_CC の上限が広いのは, 水中の
pseudo-diequatorial 配座 (d_CC ~4.5 Å) も反応物に入れるため。OPES の間だけ d_CC に 3.7 Å の上の壁をかけ
(反応できる形の目安), 反応と関係の薄い広い配座を OPES が埋めに行かないようにしている (経路 US には壁は無い)。

### 経路と経路に沿った自由エネルギー (`src/cm_mlmm/rxpath.py`)

1. **FES**: OPES は COLVAR の `opes.bias` で再重み付け (最初の `transient` 割を捨てる), MetaD は −γ/(γ−1) V。
   壁のエネルギーは OPES のカーネルの重みにも再重み付けにも入れない (壁がある系の FES になる)。以前は入れていて, 壁に
   深く当たったフレームが重みを独占し, バイアスが育たなかった。以前の実行は `--resume` で続けられない (OPES の設定が
   変わるのでエラーで止まる)。`--analyze-only` で古い COLVAR を解析し直しても `opes.bias` だけを使う
2. **経路** (`--path-method`)
   * `string` (既定): 反応した軌跡 (最後に R を出てから最初に P に入るまで; COLVAR は 50 ステップごと) を初期値に,
     FES 上の zero-temperature string 法で **最小自由エネルギー経路 (MFEP)** にする。FES のサンプルされていない所には罰を置く。
     両端が R / P に入らない, 経路が未サンプルの所を通る, ときは `reactive` に戻す
   * `reactive`: 反応した軌跡を平滑化して等間隔にしたもの
   * CV が 1 本なら経路はその軸 (R の極小 → P の極小)
   * **経路の検査と修正** (2 本以上の CV): 反応した軌跡の両端の行き過ぎ (P に入った瞬間に basin の奥まで行った点など;
     線分の途中で切る) を除き, 輪と後戻りを消し (番号が離れた点が 2.5 × 間隔より近ければ間を捨てる), 経路の周りの管
     (z < 1.5 `path_zmax`) の中の |ds/dx| が `path_max_grad` (10) 以下になるまで移動平均を強める。結果は `path.json` の
     `path_check` (直す前の点は `nodes_unsanitized`)。2026-12-13 の水の経路は TS 付近に輪 (COLVAR で 2 ps 足踏みしてから
     1 フレームで P へ) と P 側の折り返しがあり, 管の中に |ds/dx| ~ 80 の崖ができて経路 US が壊れた (直すと ~10)
3. **F(s)**: path CV (Branduardi 2007) s = 経路に沿った長さ, z = 経路からのずれ。FES を経路の周りの管 (z < `tube_z`) に
   射影した F(s) = −kT ln Σ exp(−F/kT) と, 経路の点での FES の値。ΔG‡ = F(TS) − F(R の極小)。
   比較用に, 経路によらない「FES の格子上で R と P を結ぶ最も低い鞍点」からの ΔG‡ も出す (`saddle_dG_barrier_kcal`)。
4. **(オプション) 経路 US**: s に調和バイアス (`path_k`), z に上限の壁 (`path_zmax`) をかけた窓を s = 0 … L に `path_ds` 間隔で
   並べ, OPES 中に取っておいた全原子の座標 (`path_seeds.npz`) から始めて WHAM。s, z は CV 空間の格子に numpy で計算した
   スプラインの表 (経路から離れた構造でも力が消えない)。`path_us.py` は同じ設定で系を作り直し, 原子の並びが同じことを
   確かめてから座標を使う。
   計算量は精度より抑える設定 (窓 1 + 5 ps)。さらに
   - 窓の平均が生成物の basin に入り, しかも下り坂の平均力 k(<s> − 中心) が `path_end_force` (12 kJ/mol/Å) 未満
     (= 谷の底) の窓が `path_end_windows` (2) 続いたら, 残り (谷の底より奥) を飛ばす。
   - 窓を並べ終えたあと, 隣の窓とサンプルが重ならない区間 (TS 付近で窓が坂を落ちたとき) にだけ, k × `path_fill_k` (3)
     の窓を最大 `path_fill_max` (6) 個足す (出力は `path_fill.xtc` / `path_fill_md.csv`, 窓の番号は続き)。
   - それでも重ならない区間が残れば `summary.json` の `gaps_s` と `note` に書く (その両側の相対的な高さは決まらない)。
   - 始める前に経路を検査し, |ds/dx| が `path_max_grad` を超える経路 (輪・折り返し) では始めない。`path_us.py` は
     古い版で作った経路なら OPES の結果から作り直し, 保存した全原子の座標を CV の値で新しい経路の点に割り当て直す。
   - **壊れた窓**: `win_check_ps` (0.15 ps) ごとに ML 領域を調べ, 結合相手をすべて失った原子 (H が飛び去る, H2 ができる;
     H–H 以外で共有結合半径の和の 1.6 倍) や 0.5 Å より近い 2 原子, NaN, OpenMM の例外があれば, 窓の開始状態から
     時間刻み 1/2 でやり直す (`win_retries` 回)。それでもだめなら窓を捨てて (`path_failed.json`) 次の窓へ,
     `win_max_failed` (2) 窓続けて捨てたらそこで終えて, それまでの窓で WHAM する (`summary.json` の `failed_windows`)。
     やり直した窓は壊れた試行もトラジェクトリに残る。2026-12-13 の水の ML 領域のトラジェクトリでは, 完全に分解する
     1.8 ps 前 (H92 が C9 から 1.78 Å) で検出し, OPES と経路 US の約 6 万フレームでは誤検出なし。`run_cm.py` の US も同じ。
   2026-12-13 の酵素の経路なら 38 窓 × 12 ps (456 ps) が 28 + 5 窓 × 6 ps (約 200 ps) になる (底の s 2.7 で止まる)。

**注意**: 既定では生成物に入ったら止める (`stop_at = "P"`)。Claisen 転位は発エルゴン的で逆反応が起きにくく,
往復させるには長い計算が要るため。このとき FES は R 側と TS 付近はよく, P 側は浅くしか見ていない
(ΔG は目安; ΔG‡ が主)。`stop_at = "none"` で `enh_ps` まで回すと往復して FES が収束していく (OPES の `barrier` は
逆反応の障壁より大きくする)。経路に沿った US + WHAM は, 経路は OPES で決めたまま, 経路に沿った自由エネルギーを
平衡なサンプリングでもう一度出す (OPES の値の確認)。

### 経路に沿ったポテンシャルエネルギー ΔE と構造式 (`cm/path_energy.py`, 事後解析)

OPES の後で, `path.json` (経路) と `explore_<method>/ml_snapshots.xyz` (ML 領域の構造) だけを読む (MM の系は作らない;
UMA だけ使う)。何度でもやり直せる。

- `--pe-method adiabatic` (既定): 経路の点ごとに CV を調和拘束 (`--pe-k`) して ML 領域を最小化し, 前の点の構造から
  次の点へ順に進む (adiabatic mapping)。`--pe-sweep both` で P→R にも戻り, 点ごとに低い方 (行きと帰りの差 =
  履歴が大きければ別の極小に落ちている)。`--pe-relax cluster` は link H とその相手の原子だけ固定,
  `substrate` は基質だけを動かす (ポケットと水は開始構造に固定)
- `--pe-method snapshots`: 経路の管に入る OPES のスナップショットの UMA のエネルギーを, 進度のビンごとに OPES の
  バイアスで再重み付けして平均 (熱平均 <E>(s); 最小化しない)
- 図: 横軸 = 反応の進度 (経路の弧長 s / L; 0 = R, 1 = P), 上 = ΔE (R, TS, 中間体, P に印), 中 = CV, 下 = 各状態の
  基質の構造式 (RDKit)。切れかけ・できかけの結合 (`--pe-partial`, 既定 1.75–2.6 Å) は点線, TS の 2 つのアリル断片の
  結合は実線 + 破線
- ΔE は真空中の ML 領域 (クラスター) のエネルギー差で, MM の環境 (溶媒・タンパク質の残り) は入らず, ΔG とも違う
  (エントロピー・揺らぎを含まない)。酵素と水で ML 領域の中身が違う (水は基質 + 水 6 個) ので, ΔE の酵素 − 水の差は
  ポケットの効果の目安にとどまる

## 事後解析の図と記事用の動画 (`cm/analyze.py`, `cm/media.py`)

結果のディレクトリを読むだけ (系も UMA も使わない; GPU 不要, ノート PC でも可)。実行中でも途中まで描ける。

```bash
uv run python cm/analyze.py results/cm_explore                    # 図 → <out>/<env>/figures/
uv run python cm/analyze.py results/cm_explore --fmt png pdf      # 記事用にベクター形式も
uv run python cm/media.py results/cm_explore                      # 動画・静止画 → <out>/<env>/media/
uv run python cm/media.py results/cm_explore --pymol pymol        # PyMOL の高画質レンダリングも
```

**OPES** (`opes_*.png`)

- `opes_timeseries`: CV (basin の帯つき), その位置のバイアス V(t) と c(t), カーネル数, Z の時系列
- `opes_bias_buildup`: **バイアスの積み重なり** ΔV(s, t) = V − V(カーネル無し) の地図を時刻ごとに (等比の時刻;
  そこまでの軌跡とカーネルの中心)。V は KERNELS から PLUMM と同じ手順 (カーネルの併合と Z の規格化) で
  作り直し, COLVAR の `opes.bias` と比べて確かめる (`opes_analysis.json` の `replay_check`; 実データで RMS 0.001–0.01 kcal/mol)
- `opes_bias_profiles`: 経路に沿った ΔV の時間変化 / R・TS・P での ΔV(t) (谷が埋まっていく順番)
- `opes_fes_convergence`: ΔG‡・ΔG の時間変化 (COLVAR の再重み付けと, バイアスからの F = −V/(1−1/γ) の 2 通り),
  R↔P の往復回数
- `opes_fes_final`: 最後の FES の 2 通りと経路・鞍点・basin

**umbrella sampling** (`path_us_*.png` は経路 US, `us_us_*.png` は `run_cm.py` の ξ)

- `*_overview`: 窓ごとのヒストグラム (重ならない区間を赤で), 隣の窓との重なり (OVL), PMF (WHAM, ブロック
  ブートストラップの 68% 帯, umbrella integration, OPES の F(s)), 窓ごとの平均力 −k(<s> − 中心)
- `*_overlap`: 窓どうしの重なりの行列, `*_timeseries`: 窓を実行順につないだ s(t) と経路からのずれ z
- `*_convergence`: 各窓の前から 25/50/75/100 % と後ろ半分だけで WHAM した PMF と ΔG‡・ΔG
- `*_cvs` (経路 US): CV 空間の窓のサンプル, s に沿った CV (切れる / できる結合の長さ), z
- 誤差 (ブートストラップ) は窓の中の統計誤差だけで, 環境の遅い緩和は入らない。収束は `*_convergence` で見る。
  umbrella integration は重なりにあまり頼らないので, 重ならない区間がある時の確かめに使う

**トラジェクトリ** (全段階を 1 本の時間軸につなぐ)

- `md_timeseries`: 温度・密度・ポテンシャル・CV・path s・FIRES の隙間・速度
- `structure_timeseries`: Cα の RMSD, 基質の RMSD (Cα で重ねる), 基質の O から 3.5 Å 以内の **ML の水と MM の水の数**
  (FIRES が効いていれば MM の水は入ってこない)
- `rmsf`: 段階ごとの Cα の RMSF (ML 領域の残基に印)
- `contacts`: ML の XTC (0.01 ps ごと) から反応の結合 (C3–O7, C1–C9) の距離, 基質とポケットの水素結合 (占有率の高い順),
  基質のまわりの ML の水の数

**記事用** (`media/`; 動画は ffmpeg があれば MP4, 無ければ GIF。分子は matplotlib で描くので外部ソフト不要)

| ファイル | 中身 |
|---|---|
| `opes_bias.mp4` | OPES のバイアスが積み上がる動画 (CV の地図 + 直近の軌跡, 経路に沿った ΔV) |
| `reaction_opes.mp4` | OPES で R → P に移った瞬間の ML 領域 (ML の XTC) と反応の結合の距離 |
| `reaction_path.mp4` | 経路 US の窓ごとの代表構造を s の順に (間は線形補間 = 実際の動きではない) + PMF 上の点 |
| `path_states.png` | R・TS・P の代表構造 (反応の結合の距離つき) |
| `render/overview.pdb` | 全体 (B 因子 = 領域: 0 MM のタンパク質, 1 ML の残基, 2 基質, 3 ML の水, 4 近くの MM の水) |
| `render/state_{R,TS,P}.pdb`, `path_morph.pdb`, `reactive.pdb` | ML 領域 (link H を除く; CONECT つき) |
| `render/render_pymol.pml`, `render.sh` | PyMOL (ray tracing) で `overview.png`, `state_*.png`, 動画のフレーム → ffmpeg で MP4 |
| `render/render_chimerax.cxc` | ChimeraX 用 (`chimerax --nogui --offscreen render_chimerax.cxc`) |

`render/` は `cd <out>/<env>/media/render && ./render.sh` (PyMOL が `pymol` で呼べないときは
`PYMOL="python3 -m pymol" ./render.sh`)。反応の結合は CONECT に入れず PyMOL / ChimeraX の距離 (点線と数字) で描く
(状態ごとに結合が変わるため)。ChimeraX のスクリプトは未検証 (PyMOL 2.5 では確認済み)。

## 実行中の確認とログ

```bash
uv run python scripts/monitor.py results/cm_explore              # 一回だけ (終了コード 0 OK / 1 WARN / 2 FAIL)
uv run python scripts/monitor.py results/cm_explore --watch 600  # 10 分ごと (全環境が終わると止まる)
uv run python scripts/monitor.py results/cm_fires --plot         # xi の US。<env>/monitor.png も書く
tail -f results/cm_explore/run.log
```

`scripts/monitor.py` は出力ファイルを読むだけ (GPU 不要, 計算と同時に動かしてよい)。最新の結果は `<out>/monitor.txt` にも残る。
OPES / MetaD 中は basin の訪問 (R → P に届いたか, 往復の回数), opes.zed / neff, 経路と F(s) の ΔG‡ を見て,
OPES 中の ML 領域の構造 (`ml_snapshots.xyz`) でも化学のチェック (結合の切断・生成, H の移動, 解離的な経路) をする。

| 見ること | 正しく進んでいるとき | おかしいとき (WARN / FAIL) |
|---|---|---|
| 進捗 (`progress.json`) | 段階 build → steer → equilibrate → umbrella → wham → done, 残り時間 | プロセスが消えた, 20 分以上どのファイルも更新されない, `failed` (エラー文つき) |
| MD (`*_md.csv`) | 温度が設定 ±10 K, 密度 0.9–1.15 | NaN, 温度の暴走, Epot の 1000 kJ/mol 超の飛び |
| FIRES (`fires_gap_A`) | 0 以上 (ML の水が MM の水より内側) | −0.5 Å より負 (WARN), −1.5 Å より負 (FAIL) |
| 窓 (`us_w###.npy`) | `<xi>` が中心から 0.35 Å 以内, 窓の順に増える, となりの窓とヒストグラムが重なる | 中心から大きくずれる, 前半と後半で流れる, 重なりがない (WHAM が切れる), 逆戻り |
| 化学 (`us_w###.xyz`, ML 領域のスナップショット) | C3–O7 が伸びると C1–C9 が縮む (協奏的な Claisen 転位), ほかの結合は変わらない | C3–O7 が切れたのに C1–C9 ができない (解離的), ほかの結合が切れる / できる (FAIL), H が別の原子へ移る (WARN; 水どうし, Arg/Lys/Glu と基質のカルボキシ基の間など) |
| PMF | 終わった窓だけで WHAM; 反応物からの上り幅, TS を越えたら ΔG‡ と ΔG | 上りが 40 kcal/mol を超える |

化学のチェックは, 平衡化の最初 (反応物側) の ML 領域 (`ml_region.pdb`) の結合を基準にする。
座標から計算し直した xi が記録と合うことも確かめる (原子の対応の確認)。

計算側が書くログ (`results/cm_fires/`):

| ファイル | 中身 | 更新 |
|---|---|---|
| `run.log` | 画面と同じログ + 実行環境 (コマンド, GPU, 版, git のコミット) + 捕まえなかった例外 | 追記 (実行ごとに `=====` の区切り) |
| `<env>/progress.json` | 段階, 終わった窓の数, 残り時間, 窓ごとの `<xi>`・幅・時間・ns/日・FIRES の隙間・警告 | 段階ごと・窓ごとに置き換え |
| `<env>/us_windows.json` | 終わった窓の一覧 (途中でも `--analyze-only` / monitor で WHAM できる) | 窓ごと |
| `<env>/equil_md.csv`, `us_md.csv` | 1 ps ごとの温度・圧力・密度・エネルギー・xi・FIRES の隙間・ns/日 | 1 ps ごと |
| `<env>/us.xtc`, `us_ml.xtc`, `us_w###.xyz` | トラジェクトリ (全体 1 ps ごと, ML 領域 0.01 ps ごと), 窓ごとの ML 領域のスナップショット | 随時 |

窓ごとの簡易チェック (`<xi>` が中心から 0.35 Å 以上ずれた, FIRES の隙間が −0.5 Å より負) は `run.log` に WARNING で出る。

## 計算の中身

### 系

* 2CHT の遷移状態アナログ (TSA) から H を 2 個除いてコリスミ酸ジアニオンの TS 近傍構造を作り (`cm/cm_system.py`),
  反応座標 ξ = d(C3–O7) − d(C1–C9) を umbrella の調和バイアスで反応物側 (−1.8 Å) へ運んでから平衡化する。
* MM: タンパク質 Amber14, 水 TIP3P-FB (剛体), 0.15 M NaCl, PME (1 nm), NPT 300 K 1 bar。
* 酵素中 (`enzyme`) と水中 (`water`, 非触媒反応) の両方を計算し, ΔΔG‡ を実験 (15.4 − 24.5 = −9.1 kcal/mol) と比べる。

### ML 領域: 基質 + ポケットの側鎖 + 水, 全電荷 0 (`src/cm_mlmm/pocket.py`)

1. 側鎖 (CA–CB で切って link-atom の H を置く; Gly / Pro は除く) のうち, 基質から
   **荷電残基は 3.0 Å, 中性残基は 2.5 Å 以内** (側鎖の原子と基質の原子の最短距離, H 込み) のもの。
2. 全電荷が 0 でなければ, 余っている符号の荷電残基のうち最も遠いものを外すか, 逆符号の荷電残基のうち
   最も近いもの (+2 Å まで) を足す。境界 (3.0 Å) からのずれが小さい方を選び, 0 になるまで繰り返す。
3. 水: FIRES の中心 (基質の重心に最も近い原子) に酸素が近い順に 6 個。

2CHT (enzyme) での結果 (toy で確認; 溶媒和した直後の構造):

| | 残基 | 電荷 |
|---|---|---|
| 基質 | コリスミ酸ジアニオン (24 原子) | −2 |
| 荷電側鎖 | Arg7, Arg90, Lys60′, Glu78 | +3 −1 |
| 中性側鎖 | Phe57′, Ala59′, Leu115, Tyr108 | 0 |
| 電荷合わせで外した | Arg63′ (2.89 Å) | (+1) |
| 水 | 6 個 (中心から ≤ 8.9 Å) | 0 |
| 合計 | **149 原子 + link H 8 個** | **0** |

全電荷を 0 にするのは, mechanical embedding (ML–MM 間は固定の MM 電荷) の誤差を小さくするため。
水中の系はタンパク質がないので基質 (−2) と水だけで, 全電荷は −2 のまま。

### FIRES (`src/cm_mlmm/fires.py`)

ML の水が拡散して外へ出る (または MM の水が入ってくる) と, ML 領域の水が MM と混ざって溶媒和が壊れる。
FIRES (Rowley & Roux 2012) は **「ML の水は, ML でない水・イオンよりも常に中心原子に近い」** という順序だけを保つ。
境界の半径を決めないので, 内側の水の分布は自由に揺らぐ (球の壁のように密度を歪めない)。

    U = Σ_i Σ_j ½ k max(0, r_i − r_j)²     r_i = 内側の水の O の距離, r_j = 外側の水の O とイオンの距離 (中心原子から)

元の FIRES と同じく内側 × 外側のすべての組にかけ, OpenMM の `CustomCompoundBondForce` (3 粒子) で GPU 上で評価する
(外側の溶媒をすべて組に入れておくので, 組の一覧の作り直しが要らない。酵素の系で 6 × 7,000 ≈ 4 万組)。
k = 100 kJ/mol/Å² (組ごと)。状態ログ (`*_md.csv`) の `fires_gap_A` (最も内側の外側の溶媒 − 最も外側の内側の水) が
正なら順序が守られている。

> **注意 (2026-12-13 に修正)**: 以前の版は max / min を log-sum-exp で滑らかにして `CustomCVForce` で評価していた。
> CUDA では外側の分子が中心に ~1.7 Å 以上入り込むと CV の微分が固定小数点の力の和からあふれ, FIRES の力が実質 0
> になっていた (`fires_gap_A` が −2 Å 以上負のまま)。それより前の GPU の結果は, MM の水が ML 領域に入り込んだ
> 状態で計算されている。

FIRES で ML 領域の水が入れ替わらないので, **ML 領域の組成が固定のまま** 溶媒和を ML で扱える。
UMA Nitro は組成ごとに CUDA graph を作るので, 組成が変わらないことは速度の面でも重要。

### 高速化 (RTX 5060 Ti)

| 工夫 | 効果 |
|---|---|
| ML 領域を ~150 原子に抑える (中性側鎖 2.5 Å, 水 6 個, 上限 `max_ml_atoms = 200`) | UMA の 1 回の呼び出しが速い。`neutral_cutoff`, `n_waters` で調整 |
| 組成固定 (FIRES) | Nitro の CUDA graph を作り直さない |
| ML 領域の H に HMR (3 amu) + dt 1.5 fs | 1 ps あたりの UMA 呼び出しが 1 fs より 1/3 少ない。O–H 伸縮の周期に対するステップ数は HMR なしの 1 fs と同じ程度。平衡分布は質量によらないので PMF は変わらない |
| MM は OpenMM CUDA (mixed), H 結合と水は拘束 | ~3 万原子の MM は UMA の呼び出しに比べて無視できる |
| ログ・トラジェクトリの間隔 (`[output]`) | 全体の xtc は 1 ps ごと, ML 領域は 0.01 ps ごと, 状態ログは 1 ps ごと (GPU とのやり取りは UMA に比べて小さい) |

実測 (2026-12-13, RTX 5060 Ti, `cm_explore.toml`): 酵素 (ML 141 原子, 2.5 万原子) は平衡化 7.5 ns/日・OPES 6.5 ns/日・
経路 US 5.8 ns/日, 水 (ML 42 原子, 1,800 原子) は OPES 12 ns/日・経路 US 22 ns/日。系の構築 + 運搬 + 平衡化 40 ps は
酵素 12 分, 水 4 分。今の既定 (経路 US は窓 6 ps, 生成物の谷の奥を飛ばす, 重ならない区間だけ足す) での 1 環境の目安:

| | OPES / MetaD | 経路 US (`--path-us`) |
|---|---|---|
| 酵素 | 反応までの長さ次第 (100–500 ps なら 0.4–1.9 時間, 上限 1 ns で 3.7 時間) | 約 33 窓 × 6 ps ≈ 200 ps → 約 50 分 |
| 水 | 上限 1 ns まで回ると 2 時間 | 30–45 窓 × 6 ps ≈ 180–270 ps → 10–20 分 |

(`cm/path_us.py` を別に流すときは系の構築・平衡化がもう一度かかる。xi の US (`run_cm.py`) は 34 窓 × 12 ps ≈ 0.45 ns。)
`scripts/benchmark.py` の `uma_ms_per_call` と `ns_per_day` で実測して見直す。
MD の 1 ステップの大半は UMA の計算そのもの (RTX 5060 Ti, 酵素: 16.6 ms/step のうち約 15 ms) なので,
速くするにはまず `scripts/profile_uma.py` で UMA の中身を見る (`summary.txt` に律速の手がかりを出す)。

dt の決め方: `benchmark.py` は dt ごとに Langevin の速度と, 摩擦 0 (NVE) での全エネルギーのずれを出す。
dt 1.5 / 2.0 fs (HMR あり) のずれが dt 1.0 fs (HMR なし) と同じ程度なら, その dt を使ってよい。
不安定 (温度が上がる, NaN) なら `--dt 1.0 --hmr 0`。

## うまくいかないとき

| 症状 | 対処 |
|---|---|
| `ML region has N atoms (> --max-ml-atoms)` | `neutral_cutoff` を下げる (2.0), `n_waters` を減らす |
| ML 領域の全電荷が 0 にならない (警告) | `charge_extend` を広げる, `pocket_cutoff` を変える, `pocket.json` を見て決める |
| `fires_gap_A` が負のまま (−0.5 Å より深い) | `fires_k` を上げる (200–500) |
| 不安定 (NaN, 温度上昇) | `dt 1.0`, `hmr 0` |
| monitor: `<xi>` が窓の中心からずれる (TS 付近) | `k` を上げる (1000–1500), その範囲に窓を足す (`dxi 0.05`) |
| monitor: となりの窓と重ならない | `dxi` を小さく, または `k` を下げる |
| monitor: 窓の前半と後半で `<xi>` が流れる | `win_equil_ps` を延ばす |
| monitor: 解離的 (C3–O7 が切れて C1–C9 ができない) | 生成物側の窓の構造を見る (`us_w###.xyz`); TS 近傍から両側へ走らせる, 2 次元 (C3–O7, C1–C9) にする |
| monitor: H の移動 | `us_w###.xyz` で確認。水どうしなら許容範囲, 基質のカルボキシ基が中性化されるなら ML 領域の選び方を疑う |
| Nitro が効いていない (`Nitro active: False`) | UMA のログの "UMA Nitro cannot serve this request" を確認 |
| `CUDA error: the launch timed out` / `CUDA_ERROR_LAUNCH_TIMEOUT (702)` | 自動で新しいプロセスから `--resume` して続く (`--retries`, 既定 3 回; 下の「途中で止まったとき」)。何度も出るなら, GPU が画面も出しているか確かめる: `nvidia-smi -q \| grep -i "kernel exec timeout"` が `Yes` ならウォッチドッグがある (画面を別の GPU / なしで動かす: `sudo systemctl isolate multi-user.target`)。直前の `explore_md.csv` / `explore_r*_md.csv` の温度・Epot と `COLVAR` の CV が暴れていれば系の破綻が先 (`dt 1.0`) |

## ファイル

| パス | 中身 |
|---|---|
| `cm/cm_system.py` | 2CHT の取得, TSA → コリスミ酸 TS 近傍構造, プロトン化, 基質の OpenFF パラメータ |
| `cm/explore_cm.py` | **OPES / MetaD で反応経路と経路に沿った自由エネルギー** (系の準備は run_cm.py と共通) |
| `cm/path_us.py` | (オプション) 経路に沿った umbrella sampling + WHAM |
| `cm/run_cm.py` | 系の構築 (ポケット + FIRES + HMR), 平衡化, xi の umbrella sampling, WHAM, 図 |
| `src/cm_mlmm/enhanced.py` | CV の定義 (`--cv`), PLUMM の OPES / WT-MetaD, 再重み付けした FES, basin, 鞍点 |
| `src/cm_mlmm/rxpath.py` | 反応した軌跡, string 法 (MFEP), path CV, 経路に沿った F(s), 経路 US と WHAM |
| `src/cm_mlmm/mlmm.py` | ML/MM 系 (openmm-ml の `createMixedSystem`, mechanical embedding), バイアス, 平衡化, US, WHAM, HMR |
| `src/cm_mlmm/pocket.py` | 全電荷 0 のポケットの選択 |
| `src/cm_mlmm/fires.py` | FIRES (内側 × 外側の組ごとの順序拘束) |
| `src/cm_mlmm/mdout.py` | トラジェクトリ (xtc / dcd) と状態ログ (CSV) |
| `src/cm_mlmm/runlog.py` | `run.log` の設定と `progress.json` |
| `src/cm_mlmm/calc.py`, `structure.py`, `ligand_ff.py`, `config.py` | UMA / toy の計算機, 構造準備, OpenFF, 設定ファイル |
| `scripts/setup_env.sh`, `check_env.py`, `benchmark.py` | 環境構築, 動作確認 (PLUMM を含む), 速度と dt の確認 |
| `scripts/profile_uma.py` | UMA の 1 回の呼び出しの内訳 (ASE / 変換 / predict / 転送), torch.profiler による GPU の稼働率・カーネル起動数・CUDA graph, Nitro のフォールバックの有無 |
| `scripts/build_plumm_cuda.sh` | PLUMM の CUDA カーネルをビルドし直す (CUDA toolkit が必要) |
| `scripts/monitor.py` | 実行中の確認 (進捗, MD, FIRES, OPES / MetaD, 窓, 化学, 途中の PMF) |
| `cm/analyze.py` | 事後解析の図 (OPES のバイアスの積み重なり・収束, US の診断, トラジェクトリの時系列) |
| `cm/media.py` | 記事用の動画・静止画, PyMOL / ChimeraX のレンダリング用ファイル |
| `src/cm_mlmm/opes_bias.py`, `us_diag.py`, `trajio.py`, `molrender.py`, `figstyle.py` | KERNELS からのバイアスの再構成, US の診断 (重なり, ブートストラップ, umbrella integration), XTC / PDB の読み書き, 分子の描画, 図の体裁 |
| `configs/cm_explore.toml`, `cm_fires.toml`, `toy.toml` | OPES / MetaD + 経路, xi の US, 流れの確認 (他の設定に重ねる) |
| `configs/emle.toml` | 静電 embedding (EMLE) 版 (`cm_explore.toml` に重ねる; ML 領域は基質だけ) |

設定の優先順位: スクリプトの既定値 < `--config` の TOML (後のものが優先) < `--set KEY=VALUE` < コマンドラインのオプション。
`uv run python cm/run_cm.py --print-config` で全設定を TOML で表示する。使った設定は `<out>/config_used.toml` に残る。

## 注意

* mechanical embedding: ML 領域は MM の点電荷から分極しない (ML–MM の静電は固定の MM 電荷)。電荷の偏った TS では
  静電埋め込み (EMLE など) との差が出うる (Gradisteanu *et al.*, Chem. Sci. 2026 がちょうどこの反応で比較している)。
* EMLE (`--embedding emle`, `configs/emle.toml`): openmm-ml 1.9 の `emle-1.0`。
  * link-atom に対応していないので, ML 領域は基質だけ (荷電側鎖は MM 側から EMLE で効く)。電荷は −2。
    既定では FIRES の水も入れない (`--set n_waters=6` で入れられる)。
  * openmm-ml 1.9 (main ea8dacd も) の EMLE は力を 1/10 で返す (座標 Å の勾配を kJ/mol/nm として返している)。
    `mlmm._compute_emle` で直して使う (数値微分と一致することを確認)。
  * ML–MM の静電はカットオフ (1.0 nm) の内側だけ。EMLE は MM 原子を最小像で探すので, 箱の幅の半分が
    カットオフ + ML 領域の半径 より広い必要がある (水中は `water_padding = 2.5`; 足りなければ警告が出る)。
  * 負の MM 電荷が ML 原子に近づくと EMLE の静電は際限なく下がるので, 最小化は 10 反復ずつ区切る (`minimize_energy`)。
  * 毎ステップ全原子の座標と力が PythonForce で CPU を通る (EMLE の分だけ遅くなる)。
* FIRES の内側の水の数 (`n_waters`) は計算の条件の一部。結果が水の数に敏感でないか, 4 / 6 / 10 で確かめるとよい。
* ポケットの側鎖は CA–CB で切るので, 主鎖のアミド (例えば基質と水素結合する N–H) は MM のまま。

## 参考

* UMA / fairchem: <https://github.com/facebookresearch/fairchem>; openmm-ml: <https://github.com/openmm/openmm-ml>
* FIRES: Rowley & Roux, *J. Chem. Theory Comput.* 8, 3526 (2012)
* ML/MM の酵素反応 (EMLE, CM を含む): Gradisteanu *et al.*, *Chem. Sci.* (2026)
* WHAM の尤度最小化: Zhu & Hummer, *J. Comput. Chem.* 33, 453 (2012)
* OPES: Invernizzi & Parrinello, *J. Phys. Chem. Lett.* 11, 2731 (2020); PLUMM: <https://github.com/ensemblic-labs/plumm>
* string 法: E, Ren, Vanden-Eijnden, *J. Chem. Phys.* 126, 164103 (2007); path CV: Branduardi, Gervasio, Parrinello, *J. Chem. Phys.* 126, 054103 (2007)
* 2CHT: Chook, Ke, Lipscomb, *PNAS* 90, 8600 (1993)
* 実験値: 水中 ΔG‡ 24.5 kcal/mol, *B. subtilis* CM 15.4 kcal/mol (25 °C)
