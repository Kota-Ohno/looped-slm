---
title: "既存LLMに「知識破壊ゼロの思考ターボボタン」を後付けして、CoTと速度・精度を直接対決させた（SmolLM2 & Qwen2.5日本語）"
emoji: "🚀"
type: "tech"
topics: ["llm", "transformer", "pytorch", "qwen", "slm"]
published: false
---

:::message
**TL;DR（30秒でわかるこの記事のまとめ）**
- **課題**：既存の小型 LLM に推論の追加学習（LoRA）をすると、**一般の日本語能力が大きく壊れる**（実際 `Qwen2.5-0.5B` では一般日本語の Perplexity が `15.4 → 53.8` に 3.5 倍悪化した）。
- **解決策**：1周目（`T=1`＝ターボOFF）は LoRA もループも完全にバイパスし、**2周目以降（`T≥2`＝ターボON）だけ中間層ループ＋LoRA が発動する「知識破壊ゼロの思考ターボボタン」**を実装した。
- **結果①（知識破壊ゼロの証明）**：ターボOFF時は元 LLM と**ビット単位で完全一致（最大差分 `0.000000`・PPL劣化 `+0.0000`）**を構造的に保証。
- **結果②（深ループ安定化＆OOD向上）**：前作で起きた `T=6` 以降の精度低下を「元スケール保存型ブレンディング」で解消し、**英語 `SmolLM2-135M`（`32% → 57.7%`）・日本語 `Qwen2.5-0.5B`（`34% → 56.3%`）ともに `T=8` まで単調上昇**。
- **結果③（CoT との直接対決）**：文章で考える CoT は精度最強（`99%`）だが **580〜666 ms/問**かかる。ターボONは 1 トークン即答で **4.5〜6.8 倍高速（89〜148 ms/問）** かつ忘却ゼロ、という明確な棲み分けを実測した。
:::

## はじめに：前作の伏線と「2つの現実的な壁」

[前回の記事](https://zenn.dev/shakebenn/articles/509de5ca07b914) では、Transformer の中間層をぐるぐる回す **Looped Transformer** を検証し、既存の学習済み小型 LLM（`SmolLM2-135M`）への後付けでも未見の多段推論（OOD）が `31.3% → 50.7%` に伸びることを確認しました。

しかし、実用化に向けて次の 3 つの課題が残っていました：

1. **知識破壊（破滅的忘却）**：普通の LoRA 追加学習をすると、元のモデルが持っていた一般知識や会話力が劣化してしまう。
2. **`T=6` 以降の不安定さ**：前作の `SmolLM2-135M` では `T=4`（50.7%）から `T=6`（47.3%）へ増やすと少し精度が落ちていた。
3. **CoT（Chain-of-Thought）とのガチ対決**：そもそも「頭の中でループする」のと「文章で途中式を書き出す（CoT）」のは、精度と速度でどう違うのか？

今回はこの 3 つをまとめて解決・実測しました。対象は **英語の `SmolLM2-135M`（Llama系）** と **日本語の `Qwen2.5-0.5B-Instruct`（Qwen2系）** の 2 モデルです。

---

## 設計：「知識破壊ゼロの思考ターボボタン」の仕組み

アイデアは驚くほどシンプルです。

```mermaid
flowchart LR
    In["入力プロンプト"] --> Pre["Prelude（入口層・凍結）"]
    Pre --> Core0["Core 1周目（元重み100%・LoRA無効）"]
    Core0 -->|"ターボOFF (T=1)"| Coda["Coda（出口層・凍結）"]
    Core0 -->|"ターボON (T≥2)"| Loop["Core 2周目以降（LoRA有効＋入力再注入）"]
    Loop -->|"元スケール保存ブレンディング"| Loop
    Loop --> Coda
    Coda --> Out["出力"]
```

- **ターボ OFF（`T=1`）**：PEFT の `disable_adapter()` で追加 LoRA を完全にオフにし、元の LLM を 100% そのまま通します。これにより、**学習後にどれだけ LoRA を更新しても、ターボ OFF 時の出力は元モデルとビット単位で完全一致（差分 `0.000000`）**します。
- **ターボ ON（`T≥2`）**：1周目で得た「元モデルの自然な隠れ状態 $h_0$」とその信号の大きさ（RMS ノルム `target_rms`）を基準として記憶し、2周目以降だけ Core の LoRA とループ回路を発動させます。

### `T=6` 崩壊を直した「元スケール保存型ブレンディング」
前作では `h = h + tanh(beta) * (h_core - h)` としていましたが、ループを重ねるうちに少しずつノルムがズレて `T=6` で微減していました。
そこで今回は、**「元モデルの自然な大きさ `target_rms` に毎ループ戻す（Manifold-Scale-Preserving Loop Blending）」＋ チャネル別の学習ゲート**を導入しました：

```python
h_raw = h_prev + torch.tanh(self.beta) * (h_core - h_prev)
cur_rms = h_raw.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
h_next = h_raw * (target_rms / cur_rms).to(h_raw.dtype)
```

スクラッチ版のように「強制的に 1.0 へ潰す」のではなく、**「元モデル本来のスケール（例：5〜15）を保ったままドリフトだけを防ぐ」**のがポイントです。

### 実装の全体像（`ZeroForgettingTurboLM` の核心部分）

実際の [src/looped_slm/turbo.py](https://github.com/Kota-Ohno/looped-slm/blob/main/src/looped_slm/turbo.py) は、Llama 系（`SmolLM2`）にも Qwen2 系（`Qwen2.5`）にもそのまま使えるシンプルなラッパーです。核心は `forward` の 2 段構造にあります：

```python
# 1. ターボOFF (num_loops == 1): LoRAを完全に無効化して元モデルそのまま実行
if num_loops == 1 and not return_all_steps:
    with self.peft_model.disable_adapter():
        return {"logits": self.peft_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits}

# 2. Pass 0 (t == 0): 常にLoRA無効で元モデルの自然な表現 h_0 と基準スケール target_rms を取得
with self.peft_model.disable_adapter():
    e = self._run_layers(inputs_embeds, 0, self.core_start, ...)          # Prelude（入口）
    h = self._run_layers(e, self.core_start, self.core_end, ...)          # Core 1周目（元重み100%）
    target_rms = h.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6).detach()

# 3. Pass 1..T-1 (ターボON): ここだけ Core の LoRA + 入力再注入 + 元スケール保存ブレンディングが発動
for _ in range(1, num_loops):
    h_prev = h
    h_in = self.turbo_adapter.inject(h, e)
    h_core = self._run_layers(h_in, self.core_start, self.core_end, ...)  # LoRA有効
    h = self.turbo_adapter.blend(h_prev, h_core, target_rms)

# 4. Coda（出口層）は常に元重みのまま読み出す
with self.peft_model.disable_adapter():
    h_coda = self._run_layers(h, self.core_end, self.n_layers, ...)
    logits = self.lm_head(self.backbone.norm(h_coda))
```

本当に「知識破壊ゼロ」なのかは、[tests/test_turbo.py](https://github.com/Kota-Ohno/looped-slm/blob/main/tests/test_turbo.py) で**わざと全 LoRA 重みとゲートを `0.5` で破壊的に書き換えたあとでも `T=1` の最大差分が `0.0` になること**を単体テストで検証しています：

```python
# 全学習可能パラメータ（LoRA・ゲート）をわざと 0.5 で埋める
with torch.no_grad():
    for _, p in turbo.named_parameters():
        if p.requires_grad:
            p.fill_(0.5)

t1_logits = turbo(x, attention_mask=am, num_loops=1)["logits"]
assert (ref_logits - t1_logits).abs().max().item() == 0.0  # ビット単位で完全一致！
```

---

## 実験結果①：日本語 `Qwen2.5-0.5B-Instruct` での 3 巴対決

タスクは日本語の多段推論（`規則：大阪は京都につながる。春は夏につながる。… 大阪から出発したときの最終地点は`）で、**1〜3 段階のみ学習し、未見の 4〜6 段階（OOD）で評価**しました（リーク 0 検証済み）。
同時に、一般的な日本語解説文（光合成、地震波、統計学など）での **Perplexity（PPL：低いほど自然な日本語）** を測り、知識破壊の度合いを比較しました。

| モデル（Qwen2.5-0.5B-Instruct・日本語） | 一般日本語 PPL（劣化） | ID (1–3段) | **OOD (4–6段)** | D=4 | D=5 | D=6 | 推論時間 (`ms/問`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 無改造 Base | 15.43 (`+0.00`) | 2.0% | 0.0% | 0% | 0% | 0% | 31.6 ms |
| Standard LoRA (`T=1`) | **53.84（`+38.41` 大崩壊）** | 97.7% | 34.0% | 66% | 28% | 8% | 32.2 ms |
| CoT LoRA（平均 16.8 トークン生成） | **32.66（`+17.23` 2倍悪化）** | **99.7%** | **99.7%** | 100% | 100% | 99% | **580.5 ms** |
| **Turbo OFF (`T=1`)** | **15.43（`+0.0000`・差分 `0.0`）** | 2.0% | 0.0% | 0% | 0% | 0% | 31.6 ms |
| **Turbo ON (`T=6`)** | **15.43（忘却ゼロ）** | **98.3%** | **56.0%（+22.0pt）** | **88%** | **56%** | 24% | **129.1 ms（CoT比 4.5倍速）** |
| **Turbo ON (`T=8`)** | **15.43（忘却ゼロ）** | 96.3% | **56.3%（+22.3pt）** | 86% | 52% | **31%** | — |

### ここで見えた衝撃的な事実
1. **普通の LoRA は一般日本語を壊す**：`Standard LoRA` は PPL が `15.4 → 53.8`（3.5 倍悪化）、`CoT LoRA` でも `32.7`（2 倍悪化）と明確な破滅的忘却が起きました。一方、**ターボボタン方式は OFF 時に `0.000000` 完全一致**で一般日本語を一切壊しません。
2. **日本語 Qwen2 でも `T=8` まで無崩壊で伸びた**：`T=4 (25.3%) → T=5 (48.3%) → T=6 (56.0%) → T=8 (56.3%)` と綺麗にスケールし、`Standard LoRA`（`34.0%`）を大きく上回りました（未見の `D=4` は `66% → 88%`、`D=5` は `28% → 56%` と倍増）。

---

## 実験結果②：英語 `SmolLM2-135M`（Llama系）での 3 巴対決

同じ構造を別アーキテクチャの `SmolLM2-135M`（30層・英語）でも検証しました。

| モデル（SmolLM2-135M・英語） | 一般英語 PPL（劣化） | ID (1–3段) | **OOD (4–6段)** | D=4 | D=5 | D=6 | 推論時間 (`ms/問`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard LoRA (`T=1`) | 15.06 (`+0.28`) | 94.0% | 32.0% | 43% | 35% | 18% | 34.3 ms |
| CoT LoRA（平均 16.2 トークン生成） | 14.72 (`-0.06`) | **100.0%** | **99.3%** | 100% | 99% | 99% | **666.4 ms** |
| **Turbo OFF (`T=1`)** | **14.78（`+0.0000`・差分 `0.0`）** | 12.7% | 7.0% | 9% | 6% | 6% | 34.0 ms |
| **Turbo ON (`T=4`)** | **14.78（忘却ゼロ）** | 97.3% | 48.0% | 66% | 51% | 27% | **97.9 ms（CoT比 6.8倍速）** |
| **Turbo ON (`T=6`)** | **14.78（忘却ゼロ）** | **99.0%** | 56.0% | 79% | 59% | 30% | **148.4 ms（CoT比 4.5倍速）** |
| **Turbo ON (`T=8`)** | **14.78（忘却ゼロ）** | 97.7% | **57.7%（+25.7pt）** | **84%** | **59%** | **30%** | — |

前作で `T=6` に落ちていた現象が完全に解消され、**`T=4 (48.0%) → T=5 (54.3%) → T=6 (56.0%) → T=8 (57.7%)` と `T=8` まで単調上昇**しました。

---

## CoT vs 思考ターボボタン：正直な使い分け

今回の直接対決で、両者の特徴がくっきり見えました。

| 観点 | Standard LoRA | 思考ターボボタン（Looped） | CoT（文章思考） |
| --- | --- | --- | --- |
| **一般知識の維持** | 劣化あり（特に日本語で顕著） | **完全ゼロ劣化（OFF時一致）** | 劣化あり（要対策） |
| **推論レイテンシ** | 最速（~32 ms） | **高速（89〜148 ms・1トークン即答）** | 遅い（**580〜666 ms**・16トークン超） |
| **未知の深さ（OOD）** | 弱い（32〜34%） | **強い（56〜58%、D=4は84〜88%）** | **最強（99%）** |

**結論**：「絶対精度最優先で時間に余裕があるなら CoT」が強い一方で、**「元の LLM の会話力・知識を 1 ミリも壊したくない」「リアルタイム応答（100ms 級）のまま推論力だけ底上げしたい」**というローカル SLM の実運用では、**知識破壊ゼロの思考ターボボタン**が非常に魅力的な選択肢になります。

再現コードはすべて GitHub に公開しています：
https://github.com/Kota-Ohno/looped-slm
