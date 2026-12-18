"""ジョブの設定を TOML ファイルで与える仕組み (全スクリプト共通).

優先順位:  スクリプトの組み込み既定値  <  --config の TOML (複数可, 後のものが優先)  <  --set KEY=VALUE  <  コマンドラインの各オプション

* TOML のキーはコマンドラインのオプション名 (``--prod-ps`` → ``prod_ps`` または ``prod-ps``)。
  ``[md]`` ``[umbrella]`` などの表 (セクション) は読みやすさのためのもので, 読み込み時は無視して平らにする。
* 知らないキーや choices 外の値はエラーにする (打ち間違いで既定値のまま走るのを防ぐ)。
* ``--print-config`` で, そのスクリプトの全設定 (既定値 + 読み込んだ設定) を TOML として表示して終了する。
  新しい設定ファイルの雛形はこれで作れる::

      uv run python cm/run_cm.py --print-config > configs/my_cm.toml

* 実際に使った設定は各ジョブの出力ディレクトリに ``config_used.toml`` として保存する (再現用)。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path

_SKIP = {"help", "config", "set", "print_config"}
_LAST: dict = {}  # 直近の (parser, args)。save_config が使う


def _flatten(d: dict, src: str, out: dict) -> dict:
    for k, v in d.items():
        if isinstance(v, dict):
            _flatten(v, src, out)
        else:
            out[k.replace("-", "_")] = (v, src)
    return out


def _parse_value(text: str):
    try:
        return tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        return text  # 引用符なしの文字列


def parse_with_config(parser: argparse.ArgumentParser, argv: list[str] | None = None) -> argparse.Namespace:
    """parser に --config / --set / --print-config を足して引数を解釈する。"""
    g = parser.add_argument_group("config")
    g.add_argument("--config", action="append", default=[], metavar="TOML",
                   help="設定ファイル (TOML)。複数指定すると後のものが優先")
    g.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="設定を 1 つ上書き (例: --set prod_ps=10 --set 'env=[\"enzyme\"]')")
    g.add_argument("--print-config", action="store_true", help="全設定を TOML で表示して終了")

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", action="append", default=[])
    pre.add_argument("--set", action="append", default=[])
    known, _ = pre.parse_known_args(argv)

    actions = {a.dest: a for a in parser._actions if a.dest not in _SKIP and a.dest != argparse.SUPPRESS}
    values: dict = {}
    for path in known.config:
        p = Path(path)
        if not p.exists():
            parser.error(f"config file not found: {path}")
        with open(p, "rb") as fh:
            _flatten(tomllib.load(fh), str(p), values)
    for item in known.set:
        if "=" not in item:
            parser.error(f"--set expects KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        values[k.strip().replace("-", "_")] = (_parse_value(v.strip()), "--set")

    defaults = {}
    for k, (v, src) in values.items():
        a = actions.get(k)
        if a is None:
            valid = ", ".join(sorted(d for d, x in actions.items() if x.option_strings))
            parser.error(f"unknown setting {k!r} in {src}. valid keys: {valid}")
        if not a.option_strings:
            parser.error(f"{k!r} is a positional argument; give it on the command line")
        if a.nargs in ("*", "+") and not isinstance(v, list):
            v = [v]
        if a.choices is not None:
            for x in v if isinstance(v, list) else [v]:
                if x not in a.choices:
                    parser.error(f"{k} = {x!r} (from {src}) is not one of {list(a.choices)}")
        if a.type is float and isinstance(v, int) and not isinstance(v, bool):
            v = float(v)
        defaults[k] = v
    parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    args.config_files = list(known.config)
    _LAST.update(parser=parser, args=args)
    if args.print_config:
        sys.stdout.write(dump_config(args, parser))
        raise SystemExit(0)
    return args


def _fmt(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return json.dumps(str(v), ensure_ascii=False)


def dump_config(args: argparse.Namespace, parser: argparse.ArgumentParser | None = None) -> str:
    """args を TOML 文字列にする (parser があれば引数グループごとのセクションと説明コメント付き)。"""
    parser = parser or _LAST.get("parser")
    vals = vars(args)
    lines = []
    if parser is None:
        for k in sorted(vals):
            if k not in _SKIP and k != "config_files" and vals[k] is not None:
                lines.append(f"{k} = {_fmt(vals[k])}")
        return "\n".join(lines) + "\n"
    seen = set()
    for grp in parser._action_groups:
        acts = [a for a in grp._group_actions if a.option_strings and a.dest not in _SKIP and a.dest in vals]
        if not acts:
            continue
        title = grp.title if grp.title not in ("options", "optional arguments") else "general"
        lines.append(f"\n[{title}]" if re.fullmatch(r"[A-Za-z0-9_-]+", title) else f"\n[{json.dumps(title)}]")
        for a in acts:
            seen.add(a.dest)
            if a.help and a.help != argparse.SUPPRESS:
                lines.append(f"# {a.help}" + (f"  (選択肢: {', '.join(map(str, a.choices))})" if a.choices else ""))
            elif a.choices:
                lines.append(f"# 選択肢: {', '.join(map(str, a.choices))}")
            v = vals[a.dest]
            lines.append(f"# {a.dest} =    # 未設定 (自動)" if v is None else f"{a.dest} = {_fmt(v)}")
    return "\n".join(lines).lstrip("\n") + "\n"


def save_config(args: argparse.Namespace, path: str | Path) -> Path:
    """実際に使った設定を保存する (--config で読んだファイル名もコメントで残す)。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    head = [f"# command: {' '.join(sys.argv)}"]
    head += [f"# config file: {c}" for c in getattr(args, "config_files", [])]
    path.write_text("\n".join(head) + "\n\n" + dump_config(args))
    return path


__all__ = ["dump_config", "parse_with_config", "save_config"]
