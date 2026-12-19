"""Unit tests for Task D: Japanese Multi-Step Sequential Arithmetic."""

import unittest

from looped_slm.tasks.arithmetic_ja import (
    format_arith_cot_pair,
    format_stateful_arith_cot_pair,
    generate_arith_split,
    generate_stateful_arith_split,
    verify_disjoint_arith_splits,
    verify_disjoint_stateful_arith_splits,
)


class TestArithmeticTaskJA(unittest.TestCase):
    def test_bounds_exact_states_and_zero_leakage(self):
        id_s = generate_arith_split(80, [2, 3, 4, 5], seed=101)
        h1 = {e.canonical_hash for e in id_s}
        ood_s = generate_arith_split(80, [6, 7, 8, 9], seed=102, exclude_hashes=h1)
        h2 = h1 | {e.canonical_hash for e in ood_s}
        ext_s = generate_arith_split(80, [10, 11, 12, 13], seed=103, exclude_hashes=h2)

        counts = verify_disjoint_arith_splits(id_s=id_s, ood_s=ood_s, ext_s=ext_s)
        self.assertEqual(counts, {"id_s": 80, "ood_s": 80, "ext_s": 80})

        for ex in id_s + ood_s + ext_s:
            self.assertEqual(len(ex.ops), ex.depth)
            self.assertEqual(len(ex.states), ex.depth + 1)
            self.assertEqual(ex.states[0], ex.init_val)
            self.assertEqual(ex.states[-1], ex.final_val)
            cur = ex.init_val
            self.assertTrue(0 <= cur <= 9)
            for i, d in enumerate(ex.ops):
                self.assertIn(abs(d), (1, 2, 3, 4))
                cur += d
                self.assertTrue(0 <= cur <= 9, f"State {cur} out of [0, 9]")
                self.assertEqual(cur, ex.states[i + 1])

            p_txt, t_txt = format_arith_cot_pair(ex)
            self.assertIn("最初は", p_txt)
            self.assertTrue(t_txt.endswith(f"答え：{ex.final_val}"))

    def test_stateful_arith_graph_bounds_and_zero_leakage(self):
        names = [f"n{i}" for i in range(16)]
        s_id = generate_stateful_arith_split(60, [2, 3, 4, 5], seed=201, num_nodes=16)
        h1 = {e.canonical_hash for e in s_id}
        s_ood = generate_stateful_arith_split(60, [6, 7, 8, 9], seed=202, num_nodes=16, exclude_hashes=h1)
        h2 = h1 | {e.canonical_hash for e in s_ood}
        s_ext = generate_stateful_arith_split(60, [10, 11, 12, 13], seed=203, num_nodes=16, exclude_hashes=h2)

        counts = verify_disjoint_stateful_arith_splits(s_id=s_id, s_ood=s_ood, s_ext=s_ext)
        self.assertEqual(counts, {"s_id": 60, "s_ood": 60, "s_ext": 60})

        for ex in s_id + s_ood + s_ext:
            self.assertEqual(len(ex.chain), ex.depth + 1)
            self.assertEqual(len(ex.states), ex.depth + 1)
            self.assertEqual(ex.chain[0], ex.src)
            self.assertEqual(ex.chain[-1], ex.sink)
            edge_map = {u: (v, d) for u, v, d in ex.edges}
            cur = ex.init_val
            for i in range(ex.depth):
                u = ex.chain[i]
                self.assertIn(u, edge_map)
                v, d = edge_map[u]
                self.assertEqual(v, ex.chain[i + 1])
                self.assertEqual(d, ex.ops[i])
                cur += d
                self.assertTrue(0 <= cur <= 9)
                self.assertEqual(cur, ex.states[i + 1])
            self.assertNotIn(ex.sink, edge_map)
            p_txt, t_txt = format_stateful_arith_cot_pair(ex, names)
            self.assertIn("計算規則：", p_txt)
            self.assertTrue(t_txt.endswith(f"答え：{ex.final_val}"))


if __name__ == "__main__":
    unittest.main()
