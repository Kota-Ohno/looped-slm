"""Unit tests for ZeroForgettingTurboLM verifying bitwise T=1 identity & gradient flow."""

import unittest

import torch
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

from looped_slm.turbo import ZeroForgettingTurboLM


class TestZeroForgettingTurboLM(unittest.TestCase):
    def _make_tiny_llama(self):
        cfg = LlamaConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=64,
        )
        base = LlamaForCausalLM(cfg)
        base.eval()
        return base

    def test_bitwise_zero_forgetting_at_t1_after_nonzero_lora_update(self):
        torch.manual_seed(0)
        base = self._make_tiny_llama()
        x = torch.randint(1, 128, (2, 12))
        am = torch.ones_like(x)

        with torch.no_grad():
            ref_logits = base(input_ids=x, attention_mask=am, use_cache=False).logits.clone()

        lora_cfg = LoraConfig(
            r=4,
            lora_alpha=8,
            target_modules=["q_proj", "v_proj"],
            layers_to_transform=[2, 3],
            bias="none",
        )
        peft_model = get_peft_model(base, lora_cfg)
        turbo = ZeroForgettingTurboLM(peft_model, core_start=2, core_end=4)

        # Deliberately perturb LoRA B weights AND turbo_adapter to large nonzero values!
        with torch.no_grad():
            for name, p in turbo.named_parameters():
                if p.requires_grad:
                    p.fill_(0.5)

        turbo.eval()
        with torch.no_grad():
            t1_logits = turbo(x, attention_mask=am, num_loops=1)["logits"]
            t3_logits = turbo(x, attention_mask=am, num_loops=3)["logits"]

        # T=1 (Turbo OFF) MUST be bitwise identical (0.0 diff) to unmodified base!
        max_diff_t1 = (ref_logits - t1_logits).abs().max().item()
        self.assertEqual(max_diff_t1, 0.0, f"Turbo OFF (T=1) drifted by {max_diff_t1}!")

        # T=3 (Turbo ON) MUST be meaningfully different from base!
        max_diff_t3 = (ref_logits - t3_logits).abs().max().item()
        self.assertGreater(max_diff_t3, 1e-2, "Turbo ON (T=3) had no effect!")

    def test_turbo_on_gradient_flow(self):
        torch.manual_seed(1)
        base = self._make_tiny_llama()
        lora_cfg = LoraConfig(
            r=4,
            lora_alpha=8,
            target_modules=["q_proj", "v_proj"],
            layers_to_transform=[2, 3],
            bias="none",
        )
        peft_model = get_peft_model(base, lora_cfg)
        turbo = ZeroForgettingTurboLM(peft_model, core_start=2, core_end=4)

        x = torch.randint(1, 128, (2, 10))
        am = torch.ones_like(x)
        out = turbo(x, attention_mask=am, num_loops=3, return_all_steps=True, return_diagnostics=True)
        self.assertEqual(len(out["all_logits"]), 3)
        self.assertEqual(len(out["step_deltas"]), 2)

        loss = out["logits"].mean()
        loss.backward()
        self.assertIsNotNone(turbo.turbo_adapter.beta.grad)
        lora_grads = [p.grad for n, p in turbo.named_parameters() if "lora_" in n and p.requires_grad]
        self.assertTrue(any(g is not None and g.abs().sum().item() > 0 for g in lora_grads))

    def test_generate_warp_stops_at_eos_and_respects_max_tokens(self):
        torch.manual_seed(2)
        base = self._make_tiny_llama()
        lora_cfg = LoraConfig(
            r=4,
            lora_alpha=8,
            target_modules=["q_proj", "v_proj"],
            layers_to_transform=[2, 3],
            bias="none",
        )
        peft_model = get_peft_model(base, lora_cfg)
        turbo = ZeroForgettingTurboLM(peft_model, core_start=2, core_end=4)
        turbo.eval()

        x = torch.randint(1, 128, (1, 6))
        # Case 1: max_new_tokens cap is respected even if EOS is never emitted
        gen_cap, n_cap = turbo.generate_warp(x, eos_token_id=9999, num_loops=3, max_new_tokens=4)
        self.assertEqual(len(gen_cap), 4)
        self.assertEqual(n_cap, 4)

        # Case 2: stops immediately when the greedy first token equals eos_token_id
        with torch.no_grad():
            first_tok = int(turbo(x, attention_mask=None, num_loops=3)["logits"][:, -1, :].argmax(dim=-1).item())
        gen_eos, n_eos = turbo.generate_warp(x, eos_token_id=first_tok, num_loops=3, max_new_tokens=6)
        self.assertEqual(gen_eos, [first_tok])
        self.assertEqual(n_eos, 1)

        # Case 3: num_loops=1 matches bitwise base greedy token
        with torch.no_grad():
            base_first = int(base(input_ids=x, use_cache=False).logits[:, -1, :].argmax(dim=-1).item())
        gen_t1, n_t1 = turbo.generate_warp(x, eos_token_id=base_first, num_loops=1, max_new_tokens=4)
        self.assertEqual(gen_t1, [base_first])
        self.assertEqual(n_t1, 1)


if __name__ == "__main__":
    unittest.main()
