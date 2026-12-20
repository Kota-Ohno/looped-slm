"""Japanese pointer-chasing prompt templates for paraphrase generalization (Milestone 8).

Separates 6 training templates strictly from 3 unseen evaluation paraphrase templates,
plus matching hard-negative general Japanese sentences so the Pass-0 Entry Router
cannot rely on surface template keywords.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    prefix: str
    edge_fmt: str
    sep: str
    suffix: str

    def format_prefix(self, edges: tuple[tuple[int, int], ...], names: list[str]) -> str:
        rules = self.sep.join(self.edge_fmt.format(u=names[u], v=names[v]) for u, v in edges)
        return f"{self.prefix}{rules}{self.suffix}"


# 6 templates used ONLY during training (first matches M4/M5/M7 standard template)
TRAIN_PTR_TEMPLATES: tuple[PromptTemplate, ...] = (
    PromptTemplate("std", "規則：", "{u}は{v}につながる", "。", "。経路："),
    PromptTemplate("rule_go", "ルール：", "{u}から{v}へ進む", "。", "。順路："),
    PromptTemplate("setting", "設定：", "{u}の移動先は{v}", "。", "。たどる道："),
    PromptTemplate("guide", "案内：", "{u}の行き先は{v}", "。", "。ルート："),
    PromptTemplate("relation", "関係：", "{u}の直後は{v}", "。", "。道筋："),
    PromptTemplate("list_head", "一覧：", "{u}から{v}に向かう", "。", "。進行："),
)

# 3 strictly UNSEEN templates used ONLY during evaluation (never seen by Core or Router)
UNSEEN_PTR_TEMPLATES: tuple[PromptTemplate, ...] = (
    PromptTemplate("para_m5", "条件：", "{u}の次は{v}", "、", "。道のり："),
    PromptTemplate("para_prose", "手順：", "{u}のあとには{v}が来る", "。", "。順番："),
    PromptTemplate("para_arrow", "対応：", "{u}⇒{v}", "、", "。結果の道："),
)

STANDARD_TEMPLATE: PromptTemplate = TRAIN_PTR_TEMPLATES[0]

# Extra hard negatives matching the new training-template keywords (strictly disjoint)
TRAIN_TEMPLATE_HARD_NEG: list[str] = [
    "ボードゲームのルールを初心者にわかりやすく説明するコツは何ですか？",
    "緊急時の順路案内で標識を見やすくするための工夫を教えてください。",
    "転勤に伴う引っ越しの移動先を選ぶときに確認すべきポイントを挙げてください。",
    "観光案内所で外国人旅行者からよく聞かれる質問は何ですか？",
    "週末の日帰り旅行で行き先を迷ったときの決め方を教えてください。",
    "ウェブサイトのルート設定でSEOを意識したURL設計の基本は何ですか？",
    "長編小説の構成で物語の道筋を整理するために役立つ方法を教えてください。",
    "プロジェクトの進行状況をチーム全体で共有しやすい定例会議のコツは？",
]

EVAL_TEMPLATE_HARD_NEG: list[str] = [
    "スポーツの試合でルール改正が行われる主な理由を教えてください。",
    "美術館の順路に従って鑑賞すると展示が理解しやすいのはなぜですか？",
    "新しい職場や移動先の地域に早く馴染むための工夫を3つ挙げてください。",
    "駅前の観光案内パンフレットに載せるべき便利な情報は何ですか？",
    "夏休みの家族旅行で行き先ごとに予算を立てるコツを教えてください。",
    "登山で無理のないルートと休憩計画を組む際の注意点は何ですか？",
]


def build_templated_warp_prompt_ids(
    ex,
    names: list[str],
    name_tok_ids: list[int],
    tokenizer,
    template: PromptTemplate,
) -> list[int]:
    """Encode prompt with `template` and append exact single-token `[name_tok_ids[ex.src]]`."""
    prefix_text = template.format_prefix(ex.edges, names)
    prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=True)
    return prefix_ids + [name_tok_ids[ex.src]]
