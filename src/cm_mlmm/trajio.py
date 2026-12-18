"""トラジェクトリの読み書きと簡単な解析 (事後解析; mdtraj / MDAnalysis を使わない).

  read_xtc(path)         OpenMM 同梱の XTC リーダー → (座標 (F, N, 3) Å, 箱 (F, 3, 3) Å, 時刻 ps)
  read_pdb_atoms(path)   PDB の原子 (名前, 残基, 鎖, 元素) を固定桁で読む (25k 原子でも速い)
  kabsch / align         最小二乗の重ね合わせ
  rmsd_series / rmsf     重ね合わせた後の RMSD (フレームごと) と RMSF (原子ごと)
  min_image              箱の中での最短の差ベクトル (直方体以外の箱にも対応)
  bonds_by_distance      共有結合半径から結合を推定
  write_pdb_models       複数のモデル (MODEL/ENDMDL) と CONECT を書く (PyMOL / ChimeraX 用)
  find_stages            結果のディレクトリにある段階 (平衡化, OPES, 経路 US ...) の md.csv / xtc を時間順に並べる
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .figstyle import ELEMENT_RADII

WATER = {"HOH", "WAT", "TIP3", "SOL"}
IONS = {"NA", "CL", "K", "MG", "CA", "Na+", "Cl-"}
LINK = "LNK"


def read_xtc(path, stride: int = 1, max_frames: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from openmm.app.internal.xtc_utils import read_xtc as _read

    coords, box, time, _ = _read(str(path).encode("utf-8"))
    xyz = np.transpose(coords, (2, 0, 1))[::stride] * 10.0
    box = np.transpose(box, (2, 0, 1))[::stride] * 10.0
    time = np.asarray(time)[::stride]
    if max_frames is not None and len(xyz) > max_frames:
        k = int(np.ceil(len(xyz) / max_frames))
        xyz, box, time = xyz[::k], box[::k], time[::k]
    return np.ascontiguousarray(xyz, dtype=np.float32), box, time


@dataclass
class Atoms:
    name: list[str]
    resname: list[str]
    resseq: np.ndarray
    chain: list[str]
    element: list[str]
    xyz: np.ndarray  # Å
    record: list[str] = field(default_factory=list)

    def __len__(self):
        return len(self.name)

    def select(self, fn) -> np.ndarray:
        return np.array([i for i in range(len(self)) if fn(self, i)], dtype=int)

    def res_label(self, i: int) -> str:
        return f"{self.resname[i].capitalize()}{int(self.resseq[i])}"


def _element(name: str, field_: str) -> str:
    e = field_.strip()
    if e:
        return e.capitalize()
    m = re.match(r"[A-Za-z]+", name.strip())
    s = m.group(0) if m else "X"
    return s[0].upper() if s[:2].upper() not in ("CL", "NA", "MG") else s[:2].capitalize()


def read_pdb_atoms(path) -> Atoms:
    name, resn, resi, chain, elem, xyz, rec = [], [], [], [], [], [], []
    for ln in Path(path).read_text().splitlines():
        if ln.startswith(("ATOM", "HETATM")):
            name.append(ln[12:16].strip())
            resn.append(ln[17:21].strip())
            chain.append(ln[21].strip())
            try:
                resi.append(int(ln[22:26]))
            except ValueError:
                resi.append(0)
            xyz.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            elem.append(_element(ln[12:16], ln[76:78] if len(ln) >= 78 else ""))
            rec.append(ln[:6].strip())
        elif ln.startswith("ENDMDL"):
            break
    return Atoms(name, resn, np.array(resi), chain, elem, np.array(xyz, float), rec)


def kabsch(P: np.ndarray, Q: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Q に P を重ねる回転 R と並進: P @ R.T + t ≈ Q。返り値 (R, t, 重ねた P)。"""
    w = np.ones(len(P)) if w is None else np.asarray(w, float)
    w = w / w.sum()
    pc, qc = (w[:, None] * P).sum(0), (w[:, None] * Q).sum(0)
    H = ((P - pc) * w[:, None]).T @ (Q - qc)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    t = qc - pc @ R.T
    return R, t, P @ R.T + t


def align(xyz: np.ndarray, ref: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """フレームごとに idx の原子で ref に重ねた座標 (F, N, 3)。"""
    out = np.empty_like(xyz)
    for f in range(len(xyz)):
        R, t, _ = kabsch(xyz[f, idx], ref[idx])
        out[f] = xyz[f] @ R.T + t
    return out


def rmsd_series(xyz: np.ndarray, ref: np.ndarray, fit_idx: np.ndarray,
                calc_idx: np.ndarray | None = None) -> np.ndarray:
    calc_idx = fit_idx if calc_idx is None else calc_idx
    out = np.empty(len(xyz))
    for f in range(len(xyz)):
        R, t, _ = kabsch(xyz[f, fit_idx], ref[fit_idx])
        d = xyz[f, calc_idx] @ R.T + t - ref[calc_idx]
        out[f] = np.sqrt((d * d).sum(1).mean())
    return out


def rmsf(xyz_aligned: np.ndarray, idx: np.ndarray) -> np.ndarray:
    x = xyz_aligned[:, idx]
    return np.sqrt(((x - x.mean(0)) ** 2).sum(2).mean(0))


def min_image(d: np.ndarray, box: np.ndarray | None) -> np.ndarray:
    """差ベクトル d (..., 3) を箱 (3, 3; 行が箱ベクトル, OpenMM の三角形式) で最短にする。"""
    if box is None or not np.any(box):
        return d
    d = d.copy()
    for k in (2, 1, 0):
        d -= np.round(d[..., k] / box[k, k])[..., None] * box[k]
    return d


def bonds_by_distance(xyz: np.ndarray, elements: list[str], scale: float = 1.15,
                      exclude: set[tuple[int, int]] | None = None) -> list[tuple[int, int]]:
    from scipy.spatial import cKDTree

    r = np.array([ELEMENT_RADII.get(e, 0.8) for e in elements])
    pairs = cKDTree(xyz).query_pairs(2 * r.max() * scale)
    exclude = exclude or set()
    out = []
    for i, j in sorted(pairs):
        if elements[i] == "H" and elements[j] == "H":
            continue
        if (i, j) in exclude or (j, i) in exclude:
            continue
        if np.linalg.norm(xyz[i] - xyz[j]) < scale * (r[i] + r[j]):
            out.append((i, j))
    return out


def write_pdb_models(path, atoms: Atoms, models: list[np.ndarray], keep: np.ndarray | None = None,
                     bfactor: np.ndarray | None = None, bonds: list[tuple[int, int]] | None = None) -> None:
    """models: 座標 (N, 3) Å のリスト。keep: 書く原子 (元の番号)。bonds: 元の番号の組 (CONECT に書く)。"""
    keep = np.arange(len(atoms)) if keep is None else np.asarray(keep)
    new = {int(o): k + 1 for k, o in enumerate(keep)}
    lines = []
    for m, X in enumerate(models):
        if len(models) > 1:
            lines.append(f"MODEL     {m + 1:4d}")
        for k, o in enumerate(keep):
            rec = "HETATM" if (atoms.record and atoms.record[o] == "HETATM") or atoms.resname[o] in WATER else "ATOM"
            nm = atoms.name[o]
            nm = f" {nm:<3s}" if len(nm) < 4 and len(atoms.element[o]) == 1 else f"{nm:<4s}"
            b = 0.0 if bfactor is None else float(bfactor[o])
            lines.append(f"{rec:<6s}{(k + 1) % 100000:5d} {nm}{'':1s}{atoms.resname[o]:>3s} {atoms.chain[o] or 'A':1s}"
                         f"{int(atoms.resseq[o]) % 10000:4d}    {X[o, 0]:8.3f}{X[o, 1]:8.3f}{X[o, 2]:8.3f}"
                         f"{1.0:6.2f}{b:6.2f}          {atoms.element[o]:>2s}")
        if len(models) > 1:
            lines.append("ENDMDL")
    if bonds:
        nb: dict[int, list[int]] = {}
        for i, j in bonds:
            if i in new and j in new:
                nb.setdefault(new[i], []).append(new[j])
                nb.setdefault(new[j], []).append(new[i])
        for a in sorted(nb):
            for c in range(0, len(nb[a]), 4):
                lines.append("CONECT" + f"{a:5d}" + "".join(f"{b:5d}" for b in nb[a][c:c + 4]))
    lines.append("END")
    Path(path).write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- 段階
STAGE_ORDER = ["equil", "explore", "path", "path_fill", "us"]


@dataclass
class Stage:
    name: str  # 表示名 (例: "OPES", "path US")
    dir: Path
    tag: str
    md_csv: Path
    xtc: Path | None
    xtc_ml: Path | None
    top: Path | None  # 全体 (または solute) の PDB
    top_ml: Path | None


def _stage_name(rel: str, tag: str) -> str:
    base = re.sub(r"_r\d+$", "", tag)
    rs = re.search(r"_r(\d+)$", tag)
    name = {"equil": "平衡化", "explore": "OPES/MetaD", "path": "経路 US", "path_fill": "経路 US (追加の窓)",
            "us": "US"}.get(base, base)
    if rel.startswith("path_us") and base == "equil":
        name = "経路 US 前の平衡化"
    if "metad" in rel:
        name = name.replace("OPES/MetaD", "MetaD")
    elif "opes" in rel:
        name = name.replace("OPES/MetaD", "OPES")
    return name + (f" (再開 {rs.group(1)})" if rs else "")


def find_stages(env_dir) -> list[Stage]:
    """env_dir と直下のディレクトリ (explore_*, path_us) の <tag>_md.csv を, 実行の順に並べる。"""
    env_dir = Path(env_dir)
    dirs = [env_dir] + sorted(p for p in env_dir.iterdir() if p.is_dir() and p.name.startswith("explore_")) \
        + ([env_dir / "path_us"] if (env_dir / "path_us").is_dir() else [])
    out = []
    for di, d in enumerate(dirs):
        found = []
        for f in d.glob("*_md.csv"):
            tag = f.name[:-len("_md.csv")]
            base = re.sub(r"_r\d+$", "", tag)
            rs = re.search(r"_r(\d+)$", tag)
            key = (STAGE_ORDER.index(base) if base in STAGE_ORDER else 99, int(rs.group(1)) if rs else 0, tag)
            found.append((key, tag, f))
        for _, tag, f in sorted(found):
            xtc = next((d / f"{tag}.{e}" for e in ("xtc", "dcd") if (d / f"{tag}.{e}").exists()), None)
            xml = next((d / f"{tag}_ml.{e}" for e in ("xtc", "dcd") if (d / f"{tag}_ml.{e}").exists()), None)
            top = next((d / n for n in ("system.pdb", "system_solute.pdb") if (d / n).exists()), None)
            if top is None:
                top = next((env_dir / n for n in ("system.pdb", "system_solute.pdb") if (env_dir / n).exists()), None)
            tml = d / "ml_region.pdb" if (d / "ml_region.pdb").exists() else \
                (env_dir / "ml_region.pdb" if (env_dir / "ml_region.pdb").exists() else None)
            out.append(Stage(_stage_name(str(d.relative_to(env_dir)), tag), d, tag, f, xtc, xml, top, tml))
    return out


__all__ = ["Atoms", "Stage", "align", "bonds_by_distance", "find_stages", "kabsch", "min_image", "read_pdb_atoms",
           "read_xtc", "rmsd_series", "rmsf", "write_pdb_models"]
