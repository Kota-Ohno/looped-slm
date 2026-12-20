"""Unit tests for Milestone 8 Japanese paraphrase templates & hard negatives."""

import unittest

from looped_slm.tasks.ja_templates import (
    EVAL_TEMPLATE_HARD_NEG,
    TRAIN_PTR_TEMPLATES,
    TRAIN_TEMPLATE_HARD_NEG,
    UNSEEN_PTR_TEMPLATES,
    build_templated_warp_prompt_ids,
)
from looped_slm.tasks.pointer_chasing import generate_pointer_split


class _DummyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [1, 2, 3, len(text)]


class TestJaTemplates(unittest.TestCase):
    def test_train_and_unseen_templates_are_strictly_disjoint(self):
        self.assertEqual(len(TRAIN_PTR_TEMPLATES), 6)
        self.assertEqual(len(UNSEEN_PTR_TEMPLATES), 3)

        tr_names = {t.name for t in TRAIN_PTR_TEMPLATES}
        ev_names = {t.name for t in UNSEEN_PTR_TEMPLATES}
        self.assertEqual(tr_names & ev_names, set())

        tr_prefixes = {t.prefix for t in TRAIN_PTR_TEMPLATES}
        ev_prefixes = {t.prefix for t in UNSEEN_PTR_TEMPLATES}
        self.assertEqual(tr_prefixes & ev_prefixes, set())

        tr_suffixes = {t.suffix for t in TRAIN_PTR_TEMPLATES}
        ev_suffixes = {t.suffix for t in UNSEEN_PTR_TEMPLATES}
        self.assertEqual(tr_suffixes & ev_suffixes, set())

        tr_edges = {t.edge_fmt for t in TRAIN_PTR_TEMPLATES}
        ev_edges = {t.edge_fmt for t in UNSEEN_PTR_TEMPLATES}
        self.assertEqual(tr_edges & ev_edges, set())

        self.assertEqual(set(TRAIN_TEMPLATE_HARD_NEG) & set(EVAL_TEMPLATE_HARD_NEG), set())

    def test_build_templated_warp_prompt_ids_appends_exact_src_id(self):
        ex = generate_pointer_split(1, [3], seed=7, num_nodes=16)[0]
        names = [f"n{i}" for i in range(16)]
        tok_ids = [100 + i for i in range(16)]
        tok = _DummyTokenizer()
        for tmpl in TRAIN_PTR_TEMPLATES + UNSEEN_PTR_TEMPLATES:
            p_ids = build_templated_warp_prompt_ids(ex, names, tok_ids, tok, tmpl)
            self.assertEqual(p_ids[-1], tok_ids[ex.src])
            self.assertGreater(len(p_ids), 2)


if __name__ == "__main__":
    unittest.main()
