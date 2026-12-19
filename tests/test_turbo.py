"""Unit tests for ZeroForgettingTurboLM verifying bitwise T=1 identity & gradient flow."""

import unittest

import torch
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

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

    def test_generate_warp_kv_cache_matches_uncached_exactly(self):
        from transformers.cache_utils import DynamicCache

        for arch_name, cfg_cls, mod_cls in [
            ("Llama", LlamaConfig, LlamaForCausalLM),
            ("Qwen2", Qwen2Config, Qwen2ForCausalLM),
        ]:
            torch.manual_seed(42)
            cfg = cfg_cls(
                vocab_size=128,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=6,
                num_attention_heads=4,
                num_key_value_heads=4,
                max_position_embeddings=64,
            )
            base = mod_cls(cfg).eval()
            lora_cfg = LoraConfig(
                r=4,
                lora_alpha=8,
                target_modules=["q_proj", "v_proj"],
                layers_to_transform=[2, 3],
                bias="none",
            )
            peft_model = get_peft_model(base, lora_cfg)
            turbo = ZeroForgettingTurboLM(peft_model, core_start=2, core_end=4)
            with torch.no_grad():
                for _, p in turbo.named_parameters():
                    if p.requires_grad:
                        p.fill_(0.15)
            turbo.eval()

            x = torch.randint(1, 128, (1, 10))
            for n_loops in (1, 3):
                gen_nc, n_nc = turbo.generate_warp(x, eos_token_id=9999, num_loops=n_loops, max_new_tokens=6, use_cache=False)
                gen_kv, n_kv = turbo.generate_warp(x, eos_token_id=9999, num_loops=n_loops, max_new_tokens=6, use_cache=True)
                self.assertEqual(gen_kv, gen_nc, f"{arch_name} T={n_loops}: KV tokens {gen_kv} != uncached {gen_nc}")
                self.assertEqual(n_kv, n_nc)

                # Verify single-step decoded logits match within 1e-4 (FP32)
                full_seq = torch.cat([x, torch.tensor([gen_nc[:2]], dtype=torch.long)], dim=1)
                with torch.no_grad():
                    ref_logits = turbo(full_seq, attention_mask=None, num_loops=n_loops)["logits"][:, -1, :]
                    bc = DynamicCache()
                    lc = [DynamicCache() for _ in range(n_loops - 1)] if n_loops >= 2 else None
                    _ = turbo._step_cached(full_seq[:, :-1], torch.arange(full_seq.size(1) - 1).unsqueeze(0), n_loops, bc, lc, False)
                    kv_logits = turbo._step_cached(full_seq[:, -1:], torch.tensor([[full_seq.size(1) - 1]]), n_loops, bc, lc, False)
                    diff = (ref_logits - kv_logits).abs().max().item()
                    self.assertLess(diff, 1e-4, f"{arch_name} T={n_loops}: KV logit diff {diff} >= 1e-4")

            # Also verify enable_fast_inference() merged Core matches PEFT KV-cache within 1e-4
            turbo.enable_fast_inference()
            gen_fast, n_fast = turbo.generate_warp(x, eos_token_id=9999, num_loops=3, max_new_tokens=6, use_cache=True)
            gen_ref, n_ref = turbo.generate_warp(x, eos_token_id=9999, num_loops=3, max_new_tokens=6, use_cache=False)
            self.assertEqual(gen_fast, gen_ref, f"{arch_name} fast merged != uncached PEFT")
            self.assertEqual(n_fast, n_ref)
            full_seq = torch.cat([x, torch.tensor([gen_ref[:2]], dtype=torch.long)], dim=1)
            with torch.no_grad():
                ref_l = turbo(full_seq, attention_mask=None, num_loops=3)["logits"][:, -1, :]
                bc = DynamicCache()
                lc = [DynamicCache(), DynamicCache()]
                _ = turbo._step_cached(full_seq[:, :-1], torch.arange(full_seq.size(1) - 1).unsqueeze(0), 3, bc, lc, False)
                fast_l = turbo._step_cached(full_seq[:, -1:], torch.tensor([[full_seq.size(1) - 1]]), 3, bc, lc, False)
                self.assertLess((ref_l - fast_l).abs().max().item(), 1e-4)
            turbo.disable_fast_inference()


if __name__ == "__main__":
    unittest.main()
