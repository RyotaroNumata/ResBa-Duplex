"""AI 同士のレスバ (ブラウザなしで動作確認): A の最初の一言だけ決め、あとは 2 人とも同じモデルが書く。
打っている間は相手に「入力中」だけが届き、書き終えた 1 通がまとめて相手に届く (アプリでの人とのやり取りと同じ)。

  uv run python scripts/selfplay.py --weights weights
  uv run python scripts/selfplay.py --weights weights --topic "うどんとそば" --a うどん派 --b そば派 --open "そばよりうどんの方がうまいやろ"
  uv run python scripts/selfplay.py --weights weights --chat --open "今日寝坊して会社遅刻したわ"      # 役割 = 掲示板の雑談
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from resba_duplex.aa import AA                       # noqa: E402
from resba_duplex.core import CEPAD, CPAD, STEP_SEC  # noqa: E402
from resba_duplex.engine import Engine              # noqa: E402
from resba_duplex.model import load_model           # noqa: E402
from resba_duplex.role import CHAT, resba_role      # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--weights", default="weights", help="model.safetensors か、それが入ったフォルダ")
p.add_argument("--topic", default="きのこの山とたけのこの里")
p.add_argument("--a", default="きのこの山派", help="A の立場")
p.add_argument("--b", default="たけのこの里派", help="B の立場")
p.add_argument("--open", default="きのこの山の方がたけのこの里よりうまいやろ", help="A の最初の一言")
p.add_argument("--chat", action="store_true", help="役割を「掲示板の雑談」にする (話題・立場は使わない)")
p.add_argument("--sec", type=float, default=90.0, help="会話の長さ (秒)")
p.add_argument("--pad-bias", type=float, default=1.8, help="黙りやすさ")
p.add_argument("--temperature", type=float, default=0.8)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
torch.set_grad_enabled(False)

M, CONF, ENC = load_model(a.weights, device="cuda")
E = [Engine(M, CONF, ENC, seed=a.seed + k, temperature=a.temperature, pad_bias=a.pad_bias) for k in (0, 1)]
for k in (0, 1):
    role = CHAT if a.chat else resba_role(a.topic, (a.a, a.b)[k], (a.b, a.a)[k])
    E[k].set_role(role)
    print(f"役割 {'AB'[k]}: {role}")
print()

cur, last = [[], []], [0, 0]
force = [CEPAD] + ENC.encode(a.open)                  # A の最初の一言 (人が決めたもの)


def post(k, text):
    print(f"{E[k].s * STEP_SEC:5.1f}s  {'AB'[k]}: {text}", flush=True)


def flush(k):
    if cur[k]:
        x = ENC.decode(cur[k]).strip()
        cur[k].clear()
        E[1 - k].set_typing(False)
        if x:
            post(k, x)
            E[1 - k].say(x)


for s in range(round(a.sec / STEP_SEC)):
    for k in (0, 1):
        x = E[k].step()["a"]
        if k == 0 and s < len(force):
            x = E[k].a_prev = force[s]
        if x in E[k].aa:                                  # AA は 1 個で 1 通
            flush(k)
            post(k, f"【{AA[E[k].aa[x]]['name']}】")
            E[1 - k].say_aa(E[k].aa[x])
        elif x == CEPAD:                                  # 書き出しの印 = 前の 1 通の終わり
            flush(k)
        elif x != CPAD:
            if not cur[k]:
                E[1 - k].set_typing(True)                 # 相手には「入力中」だけが届く
            cur[k].append(x)
            last[k] = s
        elif cur[k] and s - last[k] > 10:                 # 0.8 秒書かなければ 1 通として送る
            flush(k)
flush(0)
flush(1)
