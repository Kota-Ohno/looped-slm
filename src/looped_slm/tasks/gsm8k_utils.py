"""Utilities for GSM8K / MGSM preprocessing, answer extraction, and error analysis."""

from __future__ import annotations

import ast
import operator
import re
from typing import Optional

_CALC_MARKUP_RE = re.compile(r"<<([^<>]+)>>")
_HASH_NUM_RE = re.compile(r"####\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)")
_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_EQ_CAND_RE = re.compile(r"([0-9\.\+\-\*/\(\)\s]+)=\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)")

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_SAFE_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _normalize_number(num_str: str) -> str:
    return num_str.strip().lstrip("$").replace(",", "")


def extract_gold_answer(answer_text: str) -> Optional[str]:
    """Extract numeric string after `####`, stripping `$` and commas."""
    matches = _HASH_NUM_RE.findall(answer_text)
    if not matches:
        return None
    return _normalize_number(matches[-1])


def extract_equations_target(answer_text: str) -> Optional[str]:
    """Extract `<<expr=val>>` annotations into compact `eq1; eq2\n#### gold` format."""
    eqs = [eq.strip() for eq in _CALC_MARKUP_RE.findall(answer_text) if eq.strip()]
    gold = extract_gold_answer(answer_text)
    if not eqs or gold is None:
        return None
    return "; ".join(eqs) + f"\n#### {gold}"


def strip_calculator_markup(answer_text: str) -> str:
    """Remove GSM8K `<<...>>` calculator annotations while keeping natural CoT + `#### gold`."""
    cleaned = _CALC_MARKUP_RE.sub("", answer_text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.splitlines()]
    return "\n".join(line for line in lines if line)


def _find_last_boxed_content(text: str) -> Optional[str]:
    marker = r"\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        return None
    start = idx + len(marker)
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    return text[start : pos - 1]


def extract_predicted_number(text: str) -> Optional[str]:
    """Extract predicted final number: `####` -> last `\\boxed{...}` -> last number fallback."""
    hash_matches = _HASH_NUM_RE.findall(text)
    if hash_matches:
        return _normalize_number(hash_matches[-1])

    boxed = _find_last_boxed_content(text)
    if boxed is not None:
        boxed_nums = _NUM_RE.findall(boxed)
        if boxed_nums:
            return _normalize_number(boxed_nums[-1])

    fallback = _NUM_RE.findall(text)
    if fallback:
        return _normalize_number(fallback[-1])
    return None


def is_numeric_match(pred: Optional[str], gold: str, tol: float = 1e-4) -> bool:
    """Safe floating-point comparison between extracted prediction and gold answer."""
    if pred is None:
        return False
    try:
        return abs(float(_normalize_number(pred)) - float(_normalize_number(gold))) <= tol
    except (ValueError, TypeError):
        return False


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
        return _SAFE_UNARYOPS[type(node.op)](_eval_ast_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        return _SAFE_BINOPS[type(node.op)](left, right)
    raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def safe_eval_arithmetic(expr: str) -> Optional[float]:
    expr = expr.strip()
    if not expr or not re.fullmatch(r"[0-9\.\+\-\*/\(\)\s]+", expr):
        return None
    try:
        tree = ast.parse(expr, mode="eval")
        val = _eval_ast_node(tree)
    except Exception:
        return None
    if val != val or val in (float("inf"), float("-inf")):
        return None
    return val


_safe_eval_arithmetic = safe_eval_arithmetic


def has_arithmetic_error(pred_text: str, tol: float = 1e-3) -> bool:
    """Return True if any simple `lhs = rhs` arithmetic equation in `pred_text` is numerically wrong."""
    for lhs, rhs_raw in _EQ_CAND_RE.findall(pred_text):
        lhs_s = lhs.strip()
        if not any(op in lhs_s for op in "+-*/"):
            continue
        val = _safe_eval_arithmetic(lhs_s)
        if val is None:
            continue
        try:
            rhs_val = float(_normalize_number(rhs_raw))
        except ValueError:
            continue
        if abs(val - rhs_val) > tol:
            return True
    return False


def classify_math_error(pred_text: str, pred_num: Optional[str], gold: str, hit_max_tokens: bool) -> str:
    """Classify a math prediction outcome into one of five diagnostic buckets."""
    if is_numeric_match(pred_num, gold):
        return "correct"
    if hit_max_tokens and "####" not in pred_text:
        return "truncated"
    if pred_num is None:
        return "no_number"
    if has_arithmetic_error(pred_text):
        return "arithmetic_error"
    return "setup_or_logic_error"


def _normalize_question(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def verify_disjoint_questions(train_questions: list[str], test_questions: list[str]) -> int:
    """Assert zero normalized question overlap between train and test splits."""
    train_norm = {_normalize_question(q) for q in train_questions}
    test_norm = {_normalize_question(q) for q in test_questions}
    overlap = train_norm & test_norm
    assert len(overlap) == 0, f"Found {len(overlap)} overlapping questions between train and test!"
    return 0
