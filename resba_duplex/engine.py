"""実時間エンジン: 80 ms ごとに step() を呼ぶと 1 マス進む。

- 相手 (人) の入力は「状態」だけが届く: 打っている最中は TYPING の印、止まれば PAD。打っている内容は届かない。
- 送信された文は、送った時点から 1 マス 1 token でモデルに届く。AA は番号 1 つで届く。
- モデルは毎マス「1 token 書く / 黙る (PAD) / 書き出しの印 (EPAD)」を自分で決める。
- KV キャッシュで 1 マスずつ計算する。学習の最長 (1500 マス = 120 秒) を超えたら、先頭 (BOS と役割) と直近 keep マスだけで計算し直す。
"""
from __future__ import annotations

import torch

from resba_duplex.aa import aa_ids
from resba_duplex.core import BAN_IDS, CBOS, CEPAD, CPAD, STEP_SEC
from resba_duplex.model import bias_from_conf
from resba_duplex.role import role_streams


def sample(logits, g, temperature=0.8, top_k=50, pad_bias=0.0, epad_bias=0.0, ban=()):
    """logits [..., V] → token [...]。PAD / EPAD の logit に bias を足してから温度・top-k"""
    T = max(temperature, 1e-4)
    lg = logits.float() / T
    lg[..., CPAD] += pad_bias / T
    lg[..., CEPAD] += epad_bias / T
    if ban:
        lg[..., list(ban)] = -float("inf")
    if top_k:
        v, _ = torch.topk(lg, top_k, -1)
        lg[lg < v[..., -1:]] = -float("inf")
    return torch.multinomial(torch.softmax(lg.reshape(-1, lg.shape[-1]), -1), 1, generator=g).reshape(lg.shape[:-1])


class Stepper:
    """logits(a_prev, u_prev) を毎マス呼ぶ (a_prev / u_prev = 1 マス前の自分の出力 / 届いた相手の token)"""

    def __init__(self, model, max_ctx=1500, keep=750):
        self.m, self.max_ctx, self.keep = model, max_ctx, keep
        self.dev = next(model.parameters()).device
        self.reset()

    def reset(self):
        self.hist, self.cache = [], None                       # hist = これまでに入れた (a_in, u_in)
        self.pin = 1                                           # 計算し直しで先頭に残すマス数 (BOS、役割を流せばその分も)

    def _t(self, x):
        return torch.full((1,), int(x), dtype=torch.long, device=self.dev)

    @torch.no_grad()
    def _kv(self, a, u):
        x = self.m.embed(a, u)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            out = self.m.lm.model(inputs_embeds=x, past_key_values=self.cache, use_cache=True)
            lg = self.m.lm.lm_head(out.last_hidden_state[:, -1])
        self.cache = out.past_key_values
        return lg.float()

    def _batch(self, pairs):
        return self._kv(torch.stack([x for x, _ in pairs], 1), torch.stack([y for _, y in pairs], 1))

    @torch.no_grad()
    def prefill(self, a_seq, u_seq):
        """会話の前に、決まった流れ (役割) を先に通す。reset 直後に呼ぶ。戻り値 (a_prev, u_prev) = 次の logits() に渡す値"""
        assert not self.hist, "prefill は reset 直後に"
        pairs = [(self._t(CBOS), self._t(CPAD))] + [(self._t(x), self._t(y)) for x, y in zip(a_seq[:-1].tolist(), u_seq[:-1].tolist())]
        self._batch(pairs)
        self.hist = pairs
        self.pin = len(pairs)
        return int(a_seq[-1]), int(u_seq[-1])

    @torch.no_grad()
    def logits(self, a_prev, u_prev):
        """戻り値 [1, V] (fp32)"""
        self.hist.append((self._t(a_prev), self._t(u_prev)))
        if len(self.hist) > self.max_ctx:                      # 直近だけで計算し直す (先頭 pin マスは残す)
            keep = min(self.keep, self.max_ctx - self.pin - 100)
            self.hist = self.hist[:self.pin] + self.hist[-keep:]
            self.cache = None
            return self._batch(self.hist)
        a, u = self.hist[-1]
        return self._kv(a[:, None], u[:, None])


class Engine:
    """1 会話ぶん。say() / say_aa() / set_typing() で相手の動きを渡し、80 ms ごとに step() を呼ぶ"""

    def __init__(self, model, conf, enc, seed=0, temperature=0.8, top_k=50, pad_bias=None, max_ctx=1500, keep=750):
        self.m, self.enc = model, enc
        self.temperature, self.top_k = temperature, top_k
        pb, eb = bias_from_conf(conf)
        self.pad_bias = pb if pad_bias is None else pad_bias
        self.epad_bias = eb
        self.typing_id = conf["chat_typing"]
        self.aa = {i: k for k, i in aa_ids(enc).items() if k in conf["aa_keys"]}   # {番号: key} (学習した AA だけ)
        self.ban = (self.typing_id, *(i for i in range(len(enc.tok), self.typing_id) if i not in self.aa), *BAN_IDS)   # 出さない番号
        self.max_ctx, self.keep = max_ctx, keep
        self.stepper = Stepper(model, max_ctx, keep)
        dev = next(model.parameters()).device
        self.g = torch.Generator(device=dev).manual_seed(seed)
        self.role = None
        self.reset()

    def set_role(self, text=None):
        """役割の文 (role.resba_role など) を会話の前に流して最初から。先頭に固定して残る。None で外す"""
        self.role = role_streams(self.enc, text) if text else None
        self.reset()

    def reset(self):
        self.stepper.reset()
        self.a_prev, self.u_prev = CBOS, CPAD
        if self.role is not None:
            self.a_prev, self.u_prev = self.stepper.prefill(*self.role)
            self.stepper.pin += 1                              # 役割の最後のマス (会話との境目) は次の step で入るので、そこまで固定
        self.s = 0
        self.typing = False
        self.pending = {}
        self.last_p = -1

    def set_typing(self, on):
        """相手が打っている最中か。状態だけを受け取り、打っている内容は受け取らない"""
        self.typing = bool(on)

    def say(self, text):
        """送信された文を、次のマスから 1 マス 1 token で届ける。戻り値 (始まり秒, 終わり秒)"""
        text = text.strip()
        if not text:
            return None
        s0 = p = max(self.s, self.last_p + 1)
        for tid in self.enc.encode(text):
            self.pending[p] = tid
            self.last_p = p
            p += 1
        self.typing = False
        return s0 * STEP_SEC, p * STEP_SEC

    def say_aa(self, key):
        """相手が AA を貼った: 次のマスに番号 1 つで届ける。学習していない AA なら None"""
        tid = next((i for i, k in self.aa.items() if k == key), None)
        if tid is None:
            return None
        p = self.last_p = max(self.s, self.last_p + 1)
        self.pending[p] = tid
        self.typing = False
        return p * STEP_SEC, (p + 1) * STEP_SEC

    @torch.no_grad()
    def step(self):
        """1 マス進める。戻り値 dict(s, a = 自分の出力 id, u = このマスに届いた相手の token id)"""
        lg = self.stepper.logits(self.a_prev, self.u_prev)[0]
        a = int(sample(lg, self.g, self.temperature, self.top_k, self.pad_bias, self.epad_bias, ban=self.ban))
        u = self.pending.pop(self.s, self.typing_id if self.typing else CPAD)
        out = dict(s=self.s, a=a, u=u)
        self.a_prev, self.u_prev = a, u
        self.s += 1
        return out
