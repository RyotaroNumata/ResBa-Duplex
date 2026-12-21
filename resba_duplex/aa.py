"""AA (アスキーアート) を 1 個 = 1 token で扱う。モデルは AA の文字を書かず、番号だけを出す。画面では画像 (app/aa/<key>.png) で出す。

- 一覧は resba_duplex/aa_list.txt (@@ key | 名前 | 使う場面)。番号は並び順で決まる (並べ替え・削除をしない)
- AA の本文と画像は同梱していない。画面は app/aa/<key>.png があれば画像、無ければ【名前】の文字で出す
- 番号 = トークナイザの語彙のすぐ上の空き (sarashina2.2 は 102400〜)
"""
from __future__ import annotations

import re
from pathlib import Path

from resba_duplex.core import role_id


def load_aa(path=Path(__file__).with_name("aa_list.txt")):
    """{key: {"name", "use"}} (ファイルの並び順)"""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("@@ "):
            key, name, use = (x.strip() for x in line[3:].split("|"))
            assert re.fullmatch(r"[a-z0-9_]+", key) and key not in out, key
            out[key] = {"name": name, "use": use}
    return out


AA = load_aa()


def aa_ids(enc):
    """{key: 番号}"""
    base = len(enc.tok)
    assert base + len(AA) <= role_id(enc), "AA の空き番号が足りない"
    return {k: base + i for i, k in enumerate(AA)}
