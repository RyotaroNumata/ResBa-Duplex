"""ブラウザで文字を打ってモデルとレスバするアプリ (サーバー)。

- サーバーが 80 ms ごとに 1 マス進める (実時間)。打っている間は「入力中」の状態だけをサーバーに送り、内容は送らない。
- Enter で送った文は、送った時点から 1 マス 1 token でモデルに届く。モデルは毎マス「書く / 黙る / 書き出す」を自分で決める。
- 画面 (ui.html) は素の HTML / JavaScript だけ。外部のライブラリ・CDN は使わない。
- 既定は 127.0.0.1 だけで待ち受ける。WebSocket は同じ origin からだけ受け付け、入力は長さ・型・範囲を検査する。会話は記録しない。

プロトコル (WebSocket /ws、すべて JSON):
  client → server: {"type":"start", "role": {"mode", "topic", "me", "other"} | null}  会話を最初から
                   {"type":"stop"}
                   {"type":"say", "text": str}       送った文 (最大 MAX_CHARS 字)
                   {"type":"typing", "on": bool}     打っている最中か (内容は送らない)
                   {"type":"aa", "key": str}         AA を 1 個貼る (ready の "aa" にある key)
                   {"type":"set", "pad_bias": float, "temperature": float}
  server → client: {"type":"ready", "pad_bias", "temperature", "max_chars", "aa": [{"key", "name", "img"}]}  img = app/aa/<key>.png があるか
                   {"type":"role", "text"}                               渡した役割
                   {"type":"user_start", "utt", "text", "t0", "t1"}       送った文
                   {"type":"asst_typing", "on"}                           モデルが書いている最中か
                   {"type":"asst", "seg", "text", "final"}                モデルの 1 通 (final で確定)
                   {"type":"cells", "s0", "a": [...], "u": [...]}         マスごとの種類 (0 = PAD、1 = EPAD、2 = 文字、3 = 相手が入力中)
                   {"type":"stats", "s", "ms_per_step", "behind_ms"}      約 1 秒ごと

  uv run python -m app.web --weights weights
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response

from resba_duplex.aa import AA
from resba_duplex.core import CEPAD, CPAD, STEP_SEC
from resba_duplex.engine import Engine
from resba_duplex.model import load_model
from resba_duplex.role import CHAT, HELLO, QA, resba_role

MAX_CHARS = 200
GPU = ThreadPoolExecutor(max_workers=1)            # GPU は 1 本のスレッドで直列に
M = CONF = ENC = ARGS = None
HERE = Path(__file__).parent
app = FastAPI()


@app.get("/")
async def root():
    return HTMLResponse((HERE / "ui.html").read_text(encoding="utf-8"),
                        headers={"Content-Security-Policy": "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                                 "connect-src 'self'; img-src 'self' data:",
                                 "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer"})


@app.get("/aa/{key}.png")
async def aa_png(key: str):
    if key not in AA or not (HERE / "aa" / f"{key}.png").is_file():   # 一覧にある名前だけ (パスは組み立てない)、置いてあるものだけ
        return Response(status_code=404)
    return FileResponse(HERE / "aa" / f"{key}.png", media_type="image/png", headers={"X-Content-Type-Options": "nosniff"})


def _role(r):
    """画面から来た {"mode", "topic", "me", "other"} → 役割の文。足りなければ掲示板の雑談"""
    if not isinstance(r, dict):
        return CHAT
    mode = r.get("mode")
    if mode in ("chat", "hello", "qa"):
        return {"chat": CHAT, "hello": HELLO, "qa": QA}[mode]
    v = [" ".join(x.split())[:30] if isinstance(x, str) else "" for x in (r.get("topic"), r.get("me"), r.get("other"))]
    return resba_role(*v) if mode == "resba" and all(v) else CHAT


class Session:
    """1 接続ぶん: エンジンと、表示用の 1 通の区切り"""

    def __init__(self, seed, role):
        torch.set_grad_enabled(False)
        self.E = Engine(M, CONF, ENC, seed=seed, temperature=ARGS.temperature, pad_bias=ARGS.pad_bias)
        self.role = role
        self.E.set_role(role)                            # 役割 (話題と立場) を先頭に固定して渡す
        self.seg, self.cur_a, self.last_a = 0, [], -10**9
        self.n_utt = 0
        self.wrote = None                                # モデルが書き始めたマス (EPAD)、書いていなければ None
        self.t_proc, self.n_proc = 0.0, 0

    def say(self, text):
        r = self.E.say(text)
        if r is None:
            return None
        self.n_utt += 1
        return {"type": "user_start", "utt": self.n_utt, "text": text, "t0": round(r[0], 2), "t1": round(r[1], 2)}

    def say_aa(self, key):
        r = self.E.say_aa(key)
        if r is None:
            return None
        self.n_utt += 1
        return {"type": "user_start", "utt": self.n_utt, "text": f"[{AA[key]['name']}]", "aa": key, "t0": round(r[0], 2), "t1": round(r[1], 2)}

    def step(self):
        t = time.perf_counter()
        o = self.E.step()
        self.t_proc += time.perf_counter() - t
        self.n_proc += 1
        ev, s, a, u = [], o["s"], o["a"], o["u"]
        self._out(s, a, ev)
        kind = lambda x: 0 if x == CPAD else 1 if x == CEPAD else 3 if x == self.E.typing_id else 2
        return s, kind(a), kind(u), ev

    def _out(self, s, a, ev):
        """EPAD で「書き込み中…」を出し、次の EPAD か seg_gap マスの沈黙で 1 通として確定。本文が無いまま止まれば表示だけ消える"""
        def close():
            if self.cur_a:
                self.seg += 1
                ev.append({"type": "asst", "seg": self.seg, "text": ENC.decode(self.cur_a), "final": True})
            self.cur_a = []
        if a == CPAD:
            if self.wrote is not None and s - self.last_a > ARGS.seg_gap:
                close(); self.wrote = None
                ev.append({"type": "asst_typing", "on": False})
            return
        if a in self.E.aa:                               # AA は 1 個で 1 通
            close(); self.seg += 1; key = self.E.aa[a]
            ev.append({"type": "asst", "seg": self.seg, "text": f"[{AA[key]['name']}]", "aa": key, "final": True})
            self.wrote, self.last_a = None, s
            ev.append({"type": "asst_typing", "on": False})
            return
        if a == CEPAD:
            close()
        else:
            self.cur_a.append(a)
        if self.wrote is None or a == CEPAD:
            self.wrote = s
            ev.append({"type": "asst_typing", "on": True})
        self.last_a = s

    def stats(self):
        ms = 1000 * self.t_proc / max(self.n_proc, 1)
        self.t_proc, self.n_proc = 0.0, 0
        return ms


def _num(v, lo, hi):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None
    return min(hi, max(lo, float(v)))


@app.websocket("/ws")
async def ws(websocket: WebSocket):
    origin = websocket.headers.get("origin", "")
    ok = {f"http://{h}:{ARGS.port}" for h in ("localhost", "127.0.0.1", ARGS.host)}
    if origin not in ok:                               # 別のサイトのページから繋がれないように
        await websocket.close(code=1008)
        return
    await websocket.accept()
    loop = asyncio.get_running_loop()
    state = {"sess": None, "task": None, "seed": 0}
    send_lock = asyncio.Lock()

    async def send(obj):
        async with send_lock:
            await websocket.send_text(json.dumps(obj, ensure_ascii=False))

    async def run(sess):
        try:
            await _run(sess)
        except asyncio.CancelledError:
            raise
        except Exception:                              # 会話ループの例外は黙って消えるので、ログに残す
            import traceback
            traceback.print_exc()
            raise

    async def _run(sess):
        """80 ms ごとに 1 マス。遅れたら追いつくまで続けて回し、1 秒以上遅れたら時計を合わせ直す"""
        t_next, last_stats, cells = time.perf_counter(), time.time(), dict(s0=None, a=[], u=[])
        while True:
            s, ka, ku, ev = await loop.run_in_executor(GPU, sess.step)
            if cells["s0"] is None:
                cells["s0"] = s
            cells["a"].append(ka); cells["u"].append(ku)
            for e in ev:
                await send(e)
            if len(cells["a"]) >= 3:
                await send({"type": "cells", **cells}); cells = dict(s0=None, a=[], u=[])
            now = time.perf_counter()
            if time.time() - last_stats > 1.0:
                await send({"type": "stats", "s": s, "ms_per_step": round(sess.stats(), 1),
                            "behind_ms": round(max(0.0, now - t_next) * 1000)})
                last_stats = time.time()
            t_next += STEP_SEC
            if t_next - now > 0:
                await asyncio.sleep(t_next - now)
            elif now - t_next > 1.0:
                t_next = now

    async def stop():
        if state["task"]:
            state["task"].cancel()
            try:
                await state["task"]
            except (asyncio.CancelledError, Exception):
                pass
            state["task"] = None

    await send({"type": "ready", "pad_bias": ARGS.pad_bias, "temperature": ARGS.temperature, "max_chars": MAX_CHARS,
                "aa": [{"key": k, "name": AA[k]["name"], "img": (HERE / "aa" / f"{k}.png").is_file()}
                       for k in AA if k in CONF["aa_keys"]]})
    try:
        while True:
            raw = await websocket.receive_text()
            if len(raw) > 4096:
                continue
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(msg, dict):
                continue
            typ = msg.get("type")
            if typ == "start":
                await stop()
                state["seed"] += 1
                state["sess"] = await loop.run_in_executor(GPU, Session, state["seed"], _role(msg.get("role")))
                await send({"type": "role", "text": state["sess"].role})
                state["task"] = asyncio.create_task(run(state["sess"]))
            elif typ == "stop":
                await stop()
            elif typ == "say" and state["sess"] is not None and state["task"] is not None:
                text = msg.get("text")
                if isinstance(text, str):
                    text = " ".join(text.split())[:MAX_CHARS]
                    if text:
                        r = await loop.run_in_executor(GPU, state["sess"].say, text)
                        if r:
                            await send(r)
            elif typ == "aa" and state["sess"] is not None and state["task"] is not None:
                key = msg.get("key")
                if isinstance(key, str) and key in AA:
                    r = await loop.run_in_executor(GPU, state["sess"].say_aa, key)
                    if r:
                        await send(r)
            elif typ == "typing" and state["sess"] is not None:
                await loop.run_in_executor(GPU, state["sess"].E.set_typing, msg.get("on") is True)
            elif typ == "set" and state["sess"] is not None:
                E = state["sess"].E
                pb, tp = _num(msg.get("pad_bias"), 0.0, 4.0), _num(msg.get("temperature"), 0.1, 1.5)
                if pb is not None:
                    E.pad_bias = pb
                if tp is not None:
                    E.temperature = tp
    except WebSocketDisconnect:
        pass
    finally:
        await stop()


def main():
    global M, CONF, ENC, ARGS
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="weights", help="model.safetensors か、それが入ったフォルダ")
    p.add_argument("--pad-bias", type=float, default=1.8, help="黙りやすさ (PAD の logit に足す値)。大きいほど黙りがち")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seg-gap", type=int, default=10, help="この マス数 (x 80 ms) 文字が出なければ 1 通として確定")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8032)
    ARGS = p.parse_args()
    print(f"loading {ARGS.weights} ...", flush=True)

    def load():
        global M, CONF, ENC
        torch.set_grad_enabled(False)
        M, CONF, ENC = load_model(ARGS.weights, device="cuda")
    GPU.submit(load).result()
    print(f"ready → http://{ARGS.host}:{ARGS.port}", flush=True)
    import uvicorn
    uvicorn.run(app, host=ARGS.host, port=ARGS.port, ws_max_size=64 * 1024)


if __name__ == "__main__":
    main()
