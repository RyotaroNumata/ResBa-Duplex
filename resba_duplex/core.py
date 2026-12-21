"""共通部品: 特殊 token の番号とトークナイザの包み。

80 ms の枠 (マス) ごとに、相手の流れ u と自分の流れ a がある。自分は各マスで「1 token 書く / 黙る (PAD) / 書き出しの印 (EPAD)」を出す。
特殊 token は学習時の番号 (CBOS / CPAD / CEPAD = 32759 / 32764 / 32765) のまま使い、sarashina の語彙の
「その 3 つの番号の token」と「語彙の末尾の未使用の番号」を入れ替えた番号の世界で扱う (入れ替えは自分自身が逆写像)。

語彙 (102464) の内訳:
  0〜102399       sarashina2.2 のトークナイザ
  102400〜102422  AA (1 個 = 1 token、resba_duplex/aa_list.txt の並び順)
  102459          ROLE   (役割の文を流している間の相手の印、入力だけ)
  102460          TYPING (相手が打っている最中の印、入力だけ)
  102461〜102463  特殊 3 つと入れ替える番号
"""
from __future__ import annotations

STEP_SEC = 0.08                     # 1 マス = 80 ms
CBOS, CPAD, CEPAD = 32759, 32764, 32765
SPECIAL_IDS = (CBOS, CPAD, CEPAD)
BAN_IDS = (366,)                    # 「<」を出力しない (学習データ RealPersonaChat に残っていた話者 ID「<CS>」などを書かせないため)


def model_vocab(n_tok, cfg_vocab):
    """特殊 3 つ分の未使用番号が無ければ (sarashina は語彙 = トークナイザ)、64 の倍数まで語彙を広げる"""
    return cfg_vocab if cfg_vocab - n_tok >= len(SPECIAL_IDS) else -(-(n_tok + len(SPECIAL_IDS)) // 64) * 64


def swap_map(n_tok, vocab):
    free = list(range(vocab - 1, n_tok - 1, -1))[:len(SPECIAL_IDS)]  # 語彙の末尾の未使用番号
    assert len(free) == len(SPECIAL_IDS) and all(f >= n_tok for f in free)
    sw = {}
    for s, f in zip(SPECIAL_IDS, free):
        sw[s], sw[f] = f, s
    return sw


class Tok:
    """sarashina のトークナイザを encode / decode で包む (特殊 3 つの番号を入れ替えた世界)"""

    def __init__(self, repo, revision, vocab):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(repo, revision=revision)
        self.sw = swap_map(len(self.tok), vocab)

    def _m(self, ids):
        return [self.sw.get(i, i) for i in ids]

    def encode(self, text):
        return self._m(self.tok.encode(text, add_special_tokens=False))

    def decode(self, ids):
        return self.tok.decode(self._m([i for i in ids if i not in SPECIAL_IDS]))


def typing_id(enc):
    """TYPING の番号 = 特殊 3 つと入れ替える番号のすぐ下。入力 u だけに使う"""
    vocab, n_tok = max(enc.sw) + 1, len(enc.tok)
    t = vocab - 4
    assert t >= n_tok and t not in enc.sw, "語彙に空きが無い"
    return t


def role_id(enc):
    """ROLE の番号 = TYPING のすぐ下。入力 u だけに使う"""
    return typing_id(enc) - 1
