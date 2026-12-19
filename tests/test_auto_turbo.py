"""Unit tests for AutoTurboLM (Pass-0 self-routing + dynamic halting)."""

import unittest

import torch
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

from looped_slm.auto_turbo import AutoTurboLM
from looped_slm.turbo import ZeroForgettingTurboLM


class TestAutoTurboLM(unittest.TestCase):
    def _make_auto_turbo(self):
        cfg = LlamaConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=64,
        )
        base = LlamaForCausalLM(cfg).eval()
        lora_cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], layers_to_transform=[2, 3], bias="none")
        peft_model = get_peft_model(base, lora_cfg)
        turbo = ZeroForgettingTurboLM(peft_model, core_start=2, core_end=4)
        return base, AutoTurboLM(turbo, router_bottleneck=16)

    def test_auto_off_is_bitwise_identical_to_base(self):
        torch.manual_seed(0)
        base, auto_turbo = self._make_auto_turbo()
        x = torch.randint(1, 128, (1, 10))
        am = torch.ones_like(x)

        with torch.no_grad():
            with auto_turbo.turbo_lm._adapter_off():
                ref_logits = base(input_ids=x, attention_mask=am, use_cache=False).logits.clone()

            # Perturb LoRA + turbo weights strongly
            for name, p in auto_turbo.turbo_lm.named_parameters():
                if p.requires_grad:
                    p.fill_(0.5)

            # Force router to output OFF (bias = -10.0)
            auto_turbo.entry_router.fc2.weight.zero_()
            auto_turbo.entry_router.fc2.bias.fill_(-10.0)

            res = auto_turbo.infer_single(x, attention_mask=am, max_loops=6, router_thresh=0.5)
            self.assertFalse(res["turbo_activated"])
            self.assertEqual(res["loops_used"], 1)
            self.assertEqual((ref_logits - res["logits"]).abs().max().item(), 0.0)

    def test_auto_on_activates_turbo_loops(self):
        torch.manual_seed(1)
        _, auto_turbo = self._make_auto_turbo()
        x = torch.randint(1, 128, (1, 10))
        am = torch.ones_like(x)

        with torch.no_grad():
            # Force router to output ON (bias = +10.0)
            auto_turbo.entry_router.fc2.weight.zero_()
            auto_turbo.entry_router.fc2.bias.fill_(10.0)

            # 1) Force latent halting gate to halt immediately at min_turbo_loops=2
            auto_turbo.halting_gate.fc2.weight.zero_()
            auto_turbo.halting_gate.fc2.bias.fill_(10.0)
            res_early = auto_turbo.infer_single(
                x, attention_mask=am, max_loops=6, halting_mode="latent_gate", min_turbo_loops=2
            )
            self.assertTrue(res_early["turbo_activated"])
            self.assertEqual(res_early["loops_used"], 2)

            # 2) Force latent halting gate to NEVER halt -> runs full max_loops=6
            auto_turbo.halting_gate.fc2.bias.fill_(-10.0)
            res_full = auto_turbo.infer_single(
                x, attention_mask=am, max_loops=6, halting_mode="latent_gate", min_turbo_loops=2
            )
            self.assertTrue(res_full["turbo_activated"])
            self.assertEqual(res_full["loops_used"], 6)

            # 3) Legacy coda_conf mode still works
            res_coda = auto_turbo.infer_single(
                x, attention_mask=am, max_loops=6, halting_mode="coda_conf", conf_thresh=0.999
            )
            self.assertTrue(res_coda["turbo_activated"])
            self.assertGreaterEqual(res_coda["loops_used"], 2)


if __name__ == "__main__":
    unittest.main()
