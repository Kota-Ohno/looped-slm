"""Unit tests for LoopedTransformerLM and Task A (Multi-hop Implication)."""

import unittest

import torch

from looped_slm.model import LoopedTransformerLM, ModelConfig
from looped_slm.tasks.implication import (
    ImplicationDataset,
    ImplicationVocab,
    _shortest_path_len,
    collate_implication_batch,
    generate_implication_split,
    verify_disjoint_splits,
)


class TestLoopedModelAndTask(unittest.TestCase):
    def test_looped_model_forward_backward_all_injections(self):
        for injection in ("none", "add", "gated", "concat_proj"):
            with self.subTest(injection=injection):
                cfg = ModelConfig(
                    vocab_size=64,
                    max_seq_len=64,
                    d_model=64,
                    n_heads=4,
                    d_ff=128,
                    n_prelude=1,
                    n_core=1,
                    n_coda=1,
                    default_loops=3,
                    injection=injection,
                )
                model = LoopedTransformerLM(cfg)
                x = torch.randint(0, 64, (2, 16))
                out = model(x, num_loops=4, return_all_steps=True, return_diagnostics=True)

                self.assertEqual(out["logits"].shape, (2, 16, 64))
                self.assertEqual(len(out["all_logits"]), 4)
                self.assertEqual(len(out["step_deltas"]), 4)
                self.assertTrue(torch.allclose(out["logits"], out["all_logits"][-1]))

                loss = out["logits"].sum()
                loss.backward()
                self.assertIsNotNone(model.tok_emb.weight.grad)

    def test_truncated_bptt_runs_and_computes_grads(self):
        cfg = ModelConfig(
            vocab_size=64,
            max_seq_len=64,
            d_model=64,
            n_heads=4,
            d_ff=128,
            n_prelude=1,
            n_core=1,
            n_coda=1,
            injection="concat_proj",
        )
        model = LoopedTransformerLM(cfg)
        x = torch.randint(0, 64, (2, 12))
        out = model(x, num_loops=6, bptt_steps=2)
        out["logits"].mean().backward()
        self.assertIsNotNone(model.core[0].attn.qkv.weight.grad)
        self.assertIsNotNone(model.coda[0].attn.qkv.weight.grad)
        self.assertIsNotNone(model.prelude[0].attn.qkv.weight.grad)

    def test_implication_task_exact_depths_and_zero_leakage(self):
        train = generate_implication_split(num_examples=80, depths=[1, 2, 3, 4], seed=101, num_nodes=20)
        val_id = generate_implication_split(
            num_examples=40,
            depths=[1, 2, 3, 4],
            seed=202,
            num_nodes=20,
            exclude_hashes={e.canonical_hash for e in train},
        )
        test_ood = generate_implication_split(
            num_examples=40,
            depths=[5, 6, 7, 8],
            seed=303,
            num_nodes=20,
            exclude_hashes={e.canonical_hash for e in train} | {e.canonical_hash for e in val_id},
        )

        counts = verify_disjoint_splits(train=train, val_id=val_id, test_ood=test_ood)
        self.assertEqual(counts, {"train": 80, "val_id": 40, "test_ood": 40})

        for ex in train + val_id + test_ood:
            dist = _shortest_path_len(ex.edges, ex.src, ex.tgt)
            if ex.label:
                self.assertEqual(dist, ex.depth)
            else:
                self.assertIsNone(dist)

        vocab = ImplicationVocab(num_nodes=20)
        ds = ImplicationDataset(train, vocab=vocab, max_seq_len=128)
        batch = collate_implication_batch([ds[0], ds[1], ds[2]], pad_id=vocab.pad_id)
        self.assertEqual(batch["input_ids"].shape[0], 3)
        for i in range(3):
            pos = batch["answer_pos"][i].item()
            self.assertEqual(batch["input_ids"][i, pos].item(), vocab.eq_id)

    @unittest.skipUnless(torch.cuda.is_available(), "ROCm/CUDA GPU not available")
    def test_rocm_gpu_bf16_smoke(self):
        device = torch.device("cuda")
        cfg = ModelConfig(
            vocab_size=64,
            max_seq_len=128,
            d_model=128,
            n_heads=4,
            d_ff=352,
            n_prelude=2,
            n_core=2,
            n_coda=2,
            injection="concat_proj",
        )
        model = LoopedTransformerLM(cfg).to(device)
        x = torch.randint(0, 64, (4, 64), device=device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(x, num_loops=8)
            loss = out["logits"].mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())


if __name__ == "__main__":
    unittest.main()
