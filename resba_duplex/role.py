"""会話の前に渡す役割 (話題・自分の立場・相手の立場)。PersonaPlex (arXiv:2602.06053) の text prompt と同じ考え方:
役割の文を自分の列 a に流し、その間は相手の列 u を専用の印 ROLE で埋める (印が終わった所が会話の始まり)。
推論では先頭に固定して残す (engine.Stepper.pin)。"""
from __future__ import annotations

import torch

from resba_duplex.core import CPAD, role_id


def resba_role(topic, me, other):
    return f"レスバ。話題は「{topic}」。自分は{me}、相手は{other}。"


CHAT, HELLO, QA = "掲示板の雑談。", "初対面の雑談。", "質問への回答。"


def role_streams(enc, text):
    """役割の文 → (a [P], u [P])。最後の 1 マスは a = PAD"""
    ids = enc.encode(text) + [CPAD]
    return torch.tensor(ids, dtype=torch.long), torch.full((len(ids),), role_id(enc), dtype=torch.long)
