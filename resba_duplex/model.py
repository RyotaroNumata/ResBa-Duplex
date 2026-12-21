"""モデル: sarashina2.2-1b-instruct (Llama 形) に全二重の入力を付けたもの。

入力 (1 マス = 1 位置): x_s = emb(a_{s-1}) + user_in(emb(u_{s-1}))。出力: マス s の自分の token の logits。
重み (model.safetensors) のメタデータ "config" に設定が JSON で入っている:
  base / base_revision  土台の HF リポジトリと版 (設定とトークナイザだけを取得する)
  vocab                 語彙の大きさ (102464)
  pad_w / epad_w        学習で PAD / EPAD の損失に付けた重み (推論で logit に -log w を足して確率を戻す)
  chat_role / chat_typing / aa_keys  ROLE・TYPING の番号と、学習した AA
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn

from resba_duplex.core import Tok


class DuplexLM(nn.Module):
    def __init__(self, base, revision, vocab):
        super().__init__()
        from transformers import AutoConfig, AutoModelForCausalLM
        cfg = AutoConfig.from_pretrained(base, revision=revision)
        cfg.vocab_size, cfg.use_cache = vocab, False
        self.lm = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32, attn_implementation="sdpa")
        d = cfg.hidden_size
        self.user_in = nn.Linear(d, d)

    def embed(self, a_in, u_in):
        emb = self.lm.get_input_embeddings()
        return emb(a_in) + self.user_in(emb(u_in))


def read_weights(path):
    """→ (state_dict, config)"""
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as f:
        conf = json.loads(f.metadata()["config"])
        return {k: f.get_tensor(k) for k in f.keys()}, conf


def load_model(path, device="cuda"):
    """→ (model, config, tok)。重みは bf16 (計算は CUDA なら bf16 autocast)。
    学習の出力 (fp32) を bf16 にしたときと同じ値になるよう、いったん fp32 で組んでから bf16 に落とす (回転位置の表も同じ丸めになる)"""
    if Path(path).is_dir():
        path = Path(path) / "model.safetensors"
    sd, conf = read_weights(path)
    m = DuplexLM(conf["base"], conf["base_revision"], conf["vocab"])
    m.load_state_dict({k: v.float() for k, v in sd.items()})
    del sd
    m = m.eval().to(dtype=torch.bfloat16).to(device)
    return m, conf, Tok(conf["base"], conf["base_revision"], conf["vocab"])


def bias_from_conf(conf):
    """学習で PAD / EPAD の CE に重み w を付けていたぶん、推論で logit に -log w を足して確率を戻す"""
    return -math.log(conf.get("pad_w", 1.0)), -math.log(conf.get("epad_w", 1.0))
