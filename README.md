# ResBa-Duplex

[sarashina2.2-1b-instruct](https://huggingface.co/sbintuitions/sarashina2.2-1b-instruct-v0.1) を土台にした、文字だけの全二重 (Full-duplex) レスバ AI の推論コードです。
2ch 風の画面で AI と文字でレスバできるブラウザアプリと、AI 同士にレスバさせるスクリプトが入っています (学習コードは含みません)。

解説記事: [黙ってると煽ってくるレスバ AI を作ってしまったったwww](https://zenn.dev/taaroo/articles/8a85ff8468d4c8) (Zenn)

- 0.08 秒ごとに「書く / 黙る / 書き出す」を AI が自分で決めます。ターン制ではないので、こちらが黙っていると追撃で煽ってきます。
- こちらが打っている間、AI に伝わるのは「入力中」ということだけです。打っている内容はサーバーにも送りません。
- 会話の前に「話題・AI の立場・あなたの立場」を渡すので、途中で立場が入れ替わりにくくなっています。
- ぬるぽ → ガッ や、オエー鳥などの定番 AA (23 種、1 個 = 1 token) にも対応しています。モデルは AA の中身を書かず、どれを貼るかの番号だけを出します。

## しくみ

```
あなた: 打っている間は「入力中」の印だけ、送信した文は 1 マス 1 token で届く
  → LM (sarashina2.2-1b-instruct を全体ファインチューニング、80 ms = 1 マス)
      入力 = 自分の 1 マス前の token + 相手の 1 マス前の token (足し算)
  → 自分の token / PAD (黙る) / EPAD (書き出しの印) / AA の番号
```

会話の前に、役割の文 (例: `レスバ。話題は「きのこの山とたけのこの里」。自分はたけのこの里派、相手はきのこの山派。`) を自分の列に流しておきます
([PersonaPlex](https://arxiv.org/abs/2602.06053) の text prompt と同じ考え方)。

| 場所 | 中身 |
|---|---|
| `resba_duplex/model.py` | LM (sarashina + 相手の入力の足し算) と重みの読み込み |
| `resba_duplex/engine.py` | 実時間エンジン (KV キャッシュで 1 マスずつ、120 秒を超えたら直近だけで計算し直す) |
| `resba_duplex/role.py` | 役割の文 |
| `resba_duplex/aa.py`, `aa_list.txt` | AA の番号と名前の一覧 |
| `app/` | Web サーバー (FastAPI + WebSocket) と 2ch 風の画面 |
| `scripts/selfplay.py` | AI 同士のレスバ (ブラウザなしの動作確認) |

## セットアップ

```bash
uv sync --locked
```

`uv.lock` のとおりの版で `.venv` を作ります (約 6.7 GB。PyTorch は CUDA 12.8 版)。NVIDIA の GPU が要ります (RTX 3090 24 GB で動作確認、使う VRAM は約 3 GB)。

依存パッケージには 1 週間の検疫を入れています (`pyproject.toml` の `exclude-newer = "1 week"`)。公開から 1 週間たっていない版は使わないので、
乗っ取られたパッケージの新しい版をすぐに取り込む危険を減らせます。

### 重み

| 部品 | 取得元 | ライセンス |
|---|---|---|
| LM | [`kikyo0114/ResBa-Duplex`](https://huggingface.co/kikyo0114/ResBa-Duplex) (下のコマンドで取得) | CC BY-SA 4.0 |
| sarashina の設定とトークナイザ | `sbintuitions/sarashina2.2-1b-instruct-v0.1` (自動で取得、版は固定) | MIT |

```bash
uv run hf download kikyo0114/ResBa-Duplex --local-dir weights
```

## 使い方

### ブラウザでレスバする

```bash
uv run python -m app.web --weights weights
```

`ready → http://127.0.0.1:8032` が出たらブラウザで開きます。「設定」で役割 (レスバの話題と立場、または雑談) を決めて「スレを立てる」を押すと始まります。

AA の本文と画像は同梱していません。画面には【オエー鳥】のように名前の文字で出ます。`app/aa/<key>.png` に画像を置くと、その AA は画像で出ます (詳しくは [`app/aa/README.md`](app/aa/README.md))。

別の PC から使うときは、サーバーは `127.0.0.1` のまま、SSH のポート転送で手元の `localhost:8032` に持ってきてください。

### AI 同士にレスバさせる

```bash
uv run python scripts/selfplay.py --weights weights
uv run python scripts/selfplay.py --weights weights --topic "うどんとそば" --a うどん派 --b そば派 --open "そばよりうどんの方がうまいやろ"
```

```
  1.6s  A: きのこの山の方がたけのこの里よりうまいやろ
  5.1s  B: エアプ乙 味覚死んでるん？
 11.9s  A: えぇ…
 16.1s  B: たけのこの方がチョコと生地のバランス良すぎ ガチで優勝やな
 19.1s  A: それただのクッキーやんけ
```

### 設定

| 項目 | 既定 | 説明 |
|---|---|---|
| `--pad-bias` | 1.8 | 黙りやすさ。大きいほど黙りがち、小さいほどよく喋る (画面の「設定」でも変えられる) |
| `--temperature` | 0.8 | サンプリング温度 |
| `--port` | 8032 | アプリのポート |

## 安全のための作り

- 画面は素の HTML / JavaScript だけです。外部のライブラリ・CDN・フォントは読み込みません (CSP で禁止)。
- サーバーは既定で `127.0.0.1` だけで待ち受け、WebSocket は同じ origin からだけ受け付けます。受け取る JSON は型・長さ・範囲を検査します。
- 会話は記録しません。

## 制限

- 口の悪い言い合いを学習したモデルです。煽り・暴言が出ます。安全のための追加の調整はしていません。
- 話がかみ合わない、事実と違うことを言う、同じことを繰り返す、といったことがよく起こります。
- 役割を渡していても、まれに立場が入れ替わります。
- AA は貼るだけで、AA の中身を読んで反応するわけではありません。

## ライセンス

- このリポジトリのコード: [Apache License 2.0](LICENSE)
- モデルの重み: CC BY-SA 4.0。学習データ RealPersonaChat (CC BY-SA 4.0) に合わせます。
- 含まれる部品・取得する部品のライセンスは [`NOTICE`](NOTICE) を見てください。
