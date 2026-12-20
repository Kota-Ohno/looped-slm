"""Unit tests for live AST calculator decoding (`calc_decode.py`)."""

import unittest

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

from looped_slm.calc_decode import (
    extract_pending_lhs,
    format_calc_result,
    generate_standard_with_calc,
    generate_turbo_with_calc,
)
from looped_slm.turbo import ZeroForgettingTurboLM


class _CharTokenizer:
    """Minimal deterministic character tokenizer for testing calculator injection."""

    def __init__(self, chars: str):
        self.vocab = ["<eos>"] + list(chars)
        self.c2i = {c: i for i, c in enumerate(self.vocab)}
        self.i2c = {i: c for i, c in enumerate(self.vocab)}
        self.eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self.c2i[ch] for ch in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(self.i2c[int(i)] for i in ids if not (skip_special_tokens and int(i) == 0))


class _ScriptedLlama:
    """Tiny wrapper around real LlamaForCausalLM that emits `12*3=` then verifies KV-cache."""

    def __init__(self, model: LlamaForCausalLM, tok: _CharTokenizer):
        self.model = model
        self.tok = tok
        self.script = tok.encode("12*3=")
        self.step = 0

    def __call__(self, input_ids, past_key_values=None, use_cache=True):
        out = self.model(input_ids=input_ids, past_key_values=past_key_values, use_cache=use_cache)
        logits = out.logits.clone()
        logits.fill_(-1e4)
        if self.step < len(self.script):
            logits[:, -1, self.script[self.step]] = 1e4
            self.step += 1
        else:
            logits[:, -1, self.tok.eos_token_id] = 1e4
        out.logits = logits
        return out


class TestCalcDecode(unittest.TestCase):
    def test_format_calc_result(self):
        self.assertEqual(format_calc_result(18.0), "18")
        self.assertEqual(format_calc_result(-0.0), "0")
        self.assertEqual(format_calc_result(0.0), "0")
        self.assertEqual(format_calc_result(2.5), "2.5")
        self.assertEqual(format_calc_result(1.23456), "1.2346")
        self.assertEqual(format_calc_result(3.50000), "3.5")
        self.assertEqual(format_calc_result(-42.0), "-42")

    def test_extract_pending_lhs(self):
        self.assertEqual(extract_pending_lhs("48/2=24; 48+24="), "48+24")
        self.assertEqual(extract_pending_lhs("16-3="), "16-3")
        self.assertEqual(extract_pending_lhs("1+1=2\n3*4="), "3*4")
        self.assertIsNone(extract_pending_lhs("#### 12="))
        self.assertIsNone(extract_pending_lhs("42="))
        self.assertIsNone(extract_pending_lhs("16-3"))

    def _make_tiny_turbo(self):
        tok = _CharTokenizer("0123456789+-*/=;\n# ")
        cfg = LlamaConfig(
            vocab_size=len(tok.vocab),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=64,
        )
        base = LlamaForCausalLM(cfg).eval()
        lora_cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], layers_to_transform=[1, 2], bias="none")
        peft_m = get_peft_model(base, lora_cfg)
        turbo = ZeroForgettingTurboLM(peft_m, core_start=1, core_end=3).eval()
        return tok, base, turbo

    def test_generate_standard_with_calc_injection(self):
        torch.manual_seed(0)
        tok, base, _ = self._make_tiny_turbo()
        wrapped = _ScriptedLlama(base, tok)
        x = torch.tensor([[1, 2, 3]], dtype=torch.long)

        res = generate_standard_with_calc(wrapped, tok, x, eos_token_id=tok.eos_token_id, max_new_tokens=20)
        self.assertEqual(res["calc_calls"], 1)
        self.assertEqual(tok.decode(res["generated_ids"], skip_special_tokens=True), "12*3=36")
        self.assertEqual(res["generated_ids"][-1], tok.eos_token_id)

    def test_generate_turbo_with_calc_kv_cache_matches_uncached(self):
        torch.manual_seed(3)
        tok, _, turbo = self._make_tiny_turbo()
        with torch.no_grad():
            for _, p in turbo.named_parameters():
                if p.requires_grad:
                    p.fill_(0.05)

        x = torch.tensor([[1, 2, 3]], dtype=torch.long)
        script = tok.encode("6*7=")
        orig_step = turbo._step_cached
        state = {"step": 0, "chunks": []}

        def scripted_step(step_ids, pos_ids, num_loops, base_cache, loop_caches, use_bf16):
            real_logits = orig_step(step_ids, pos_ids, num_loops, base_cache, loop_caches, use_bf16)
            state["chunks"].append((step_ids.clone(), pos_ids.clone(), real_logits.clone()))
            out = torch.full_like(real_logits, -1e4)
            if state["step"] < len(script):
                out[:, script[state["step"]]] = 1e4
                state["step"] += 1
            else:
                out[:, tok.eos_token_id] = 1e4
            return out

        turbo._step_cached = scripted_step
        with torch.no_grad():
            res = generate_turbo_with_calc(turbo, tok, x, eos_token_id=tok.eos_token_id, num_loops=3, max_new_tokens=20)
        turbo._step_cached = orig_step

        self.assertEqual(res["calc_calls"], 1)
        self.assertEqual(tok.decode(res["generated_ids"], skip_special_tokens=True), "6*7=42")

        # Verify the post-injection chunk logits match full uncached forward(prefix) exactly
        full_prefix = torch.cat([x, torch.tensor([res["generated_ids"][:-1]], dtype=torch.long)], dim=1)
        with torch.no_grad():
            ref_logits = turbo(full_prefix, num_loops=3)["logits"][:, -1, :]
        last_cached_logits = state["chunks"][-1][2]
        max_diff = (ref_logits - last_cached_logits).abs().max().item()
        self.assertLess(max_diff, 1e-5, f"KV-cache mismatch after calc injection: {max_diff}")


if __name__ == "__main__":
    unittest.main()
