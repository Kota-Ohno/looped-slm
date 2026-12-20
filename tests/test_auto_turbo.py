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

    def test_auto_warp_off_is_bitwise_identical_and_on_uses_kv_cache(self):
        torch.manual_seed(7)
        base, auto_turbo = self._make_auto_turbo()
        x = torch.randint(1, 128, (1, 10))

        with torch.no_grad():
            with auto_turbo.turbo_lm._adapter_off():
                ref_logits = base(input_ids=x, use_cache=False).logits[:, -1, :].clone()

            # Perturb LoRA + turbo weights strongly
            for _, p in auto_turbo.turbo_lm.named_parameters():
                if p.requires_grad:
                    p.fill_(0.2)

            # Force router OFF -> bitwise 0.0 match to unmodified base
            auto_turbo.entry_router.fc2.weight.zero_()
            auto_turbo.entry_router.fc2.bias.fill_(-10.0)
            res_off = auto_turbo.generate_auto_warp(
                x, eos_token_id=9999, num_loops=3, max_new_tokens_on=6, max_new_tokens_off=3, use_cache=True
            )
            self.assertFalse(res_off["turbo_activated"])
            self.assertEqual(res_off["loops_used"], 1)
            self.assertEqual(res_off["n_tokens"], 3)
            self.assertEqual((ref_logits - res_off["first_logits"]).abs().max().item(), 0.0)

            # Force router ON -> matches turbo.generate_warp(use_cache=False) identically
            auto_turbo.entry_router.fc2.bias.fill_(10.0)
            ref_gen, ref_n = auto_turbo.turbo_lm.generate_warp(
                x, eos_token_id=9999, num_loops=3, max_new_tokens=6, use_cache=False
            )
            res_on = auto_turbo.generate_auto_warp(
                x, eos_token_id=9999, num_loops=3, max_new_tokens_on=6, max_new_tokens_off=1, use_cache=True
            )
            self.assertTrue(res_on["turbo_activated"])
            self.assertEqual(res_on["loops_used"], 3)
            self.assertEqual(res_on["generated_ids"], ref_gen)
            self.assertEqual(res_on["n_tokens"], ref_n)

    def test_adaptive_mode_warp_routes_off_k1_k2_cleanly(self):
        torch.manual_seed(11)
        base, auto_turbo = self._make_auto_turbo()
        x = torch.randint(1, 128, (1, 10))

        with torch.no_grad():
            with auto_turbo.turbo_lm._adapter_off():
                ref_logits = base(input_ids=x, use_cache=False).logits[:, -1, :].clone()

            # Perturb LoRA + turbo weights strongly
            for _, p in auto_turbo.turbo_lm.named_parameters():
                if p.requires_grad:
                    p.fill_(0.2)

            auto_turbo.mode_router.fc2.weight.zero_()

            # Mode 0 (OFF, T=1): bitwise 0.0 match to unmodified base
            auto_turbo.mode_router.fc2.bias.copy_(torch.tensor([10.0, -10.0, -10.0]))
            res0 = auto_turbo.generate_adaptive_mode_warp(x, eos_token_id=9999, mode_loops=(1, 2, 3), mode_max_tokens=(3, 6, 6), use_cache=True)
            self.assertEqual(res0["mode_id"], 0)
            self.assertEqual(res0["loops_used"], 1)
            self.assertEqual(res0["n_tokens"], 3)
            self.assertEqual((ref_logits - res0["first_logits"]).abs().max().item(), 0.0)

            # Mode 1 (K=1, T=2): matches generate_warp(num_loops=2, use_cache=False)
            auto_turbo.mode_router.fc2.bias.copy_(torch.tensor([-10.0, 10.0, -10.0]))
            ref1, ref1_n = auto_turbo.turbo_lm.generate_warp(x, eos_token_id=9999, num_loops=2, max_new_tokens=6, use_cache=False)
            res1 = auto_turbo.generate_adaptive_mode_warp(x, eos_token_id=9999, mode_loops=(1, 2, 3), mode_max_tokens=(3, 6, 6), use_cache=True)
            self.assertEqual(res1["mode_id"], 1)
            self.assertEqual(res1["loops_used"], 2)
            self.assertEqual(res1["generated_ids"], ref1)
            self.assertEqual(res1["n_tokens"], ref1_n)

            # Mode 2 (K=2, T=3): matches generate_warp(num_loops=3, use_cache=False)
            auto_turbo.mode_router.fc2.bias.copy_(torch.tensor([-10.0, -10.0, 10.0]))
            ref2, ref2_n = auto_turbo.turbo_lm.generate_warp(x, eos_token_id=9999, num_loops=3, max_new_tokens=6, use_cache=False)
            res2 = auto_turbo.generate_adaptive_mode_warp(x, eos_token_id=9999, mode_loops=(1, 2, 3), mode_max_tokens=(3, 6, 6), use_cache=True)
            self.assertEqual(res2["mode_id"], 2)
            self.assertEqual(res2["loops_used"], 3)
            self.assertEqual(res2["generated_ids"], ref2)
            self.assertEqual(res2["n_tokens"], ref2_n)


if __name__ == "__main__":
    unittest.main()
