"""Unit tests for GSM8K / MGSM preprocessing and evaluation utilities."""

import unittest

from looped_slm.tasks.gsm8k_utils import (
    classify_math_error,
    extract_equations_target,
    extract_gold_answer,
    extract_predicted_number,
    has_arithmetic_error,
    is_numeric_match,
    strip_calculator_markup,
    verify_disjoint_questions,
)


class TestGSM8KUtils(unittest.TestCase):
    def test_extract_gold_answer(self):
        self.assertEqual(extract_gold_answer("So total is 72.\n#### 72"), "72")
        self.assertEqual(extract_gold_answer("Cost is $1,234.50.\n#### $1,234.50"), "1234.50")
        self.assertEqual(extract_gold_answer("Loss.\n#### -15.5"), "-15.5")
        self.assertIsNone(extract_gold_answer("No final marker here 42"))

    def test_extract_equations_target(self):
        raw = (
            "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n"
            "Natalia sold 48+24 = <<48+24=72>>72 clips altogether.\n"
            "#### 72"
        )
        self.assertEqual(extract_equations_target(raw), "48/2=24; 48+24=72\n#### 72")
        self.assertIsNone(extract_equations_target("Only text without markup.\n#### 72"))
        self.assertIsNone(extract_equations_target("<<1+1=2>>2 without marker"))

    def test_strip_calculator_markup(self):
        raw = "She buys 2 * 3 = <<2*3=6>>6 apples.\nThen 6 + 4 = <<6+4=10>>10.\n#### 10"
        cleaned = strip_calculator_markup(raw)
        self.assertNotIn("<<", cleaned)
        self.assertNotIn(">>", cleaned)
        self.assertEqual(cleaned, "She buys 2 * 3 = 6 apples.\nThen 6 + 4 = 10.\n#### 10")

    def test_extract_predicted_number_priority(self):
        self.assertEqual(extract_predicted_number("calc 123\n#### 45\nextra 99"), "45")
        self.assertEqual(extract_predicted_number(r"Answer is \boxed{18}"), "18")
        self.assertEqual(extract_predicted_number(r"Answer is \boxed{\text{18}}"), "18")
        self.assertEqual(extract_predicted_number(r"Total is \boxed{\$1,234.50}"), "1234.50")
        self.assertEqual(extract_predicted_number("Step 1: 10. Final value is -3.25 dollars."), "-3.25")
        self.assertIsNone(extract_predicted_number("Cannot determine the answer."))

    def test_is_numeric_match(self):
        self.assertTrue(is_numeric_match("1,234.0", "1234"))
        self.assertTrue(is_numeric_match("-18", "-18.00001"))
        self.assertFalse(is_numeric_match("19", "18"))
        self.assertFalse(is_numeric_match(None, "18"))
        self.assertFalse(is_numeric_match("abc", "18"))

    def test_arithmetic_error_and_classification(self):
        self.assertTrue(has_arithmetic_error("12 * 4 = 46; 46 + 2 = 48\n#### 48"))
        self.assertTrue(has_arithmetic_error("(16 - 3 - 4) * 2 = 20"))
        self.assertFalse(has_arithmetic_error("16 - 3 = 13; 13 - 4 = 9; 9 * 2 = 18"))
        self.assertFalse(has_arithmetic_error("x = 5"))
        # Zero division should safely return False instead of raising
        self.assertFalse(has_arithmetic_error("1 / 0 = 5"))

        self.assertEqual(classify_math_error("1+1=2\n#### 2", "2", "2", False), "correct")
        self.assertEqual(classify_math_error("Step 1: 16 - 3 = 13...", "13", "18", True), "truncated")
        self.assertEqual(classify_math_error("No digits", None, "18", False), "no_number")
        self.assertEqual(classify_math_error("16 - 3 = 12; 12 * 2 = 24\n#### 24", "24", "18", False), "arithmetic_error")
        self.assertEqual(classify_math_error("16 - 3 = 13\n#### 13", "13", "18", False), "setup_or_logic_error")

    def test_verify_disjoint_questions(self):
        self.assertEqual(verify_disjoint_questions(["How many apples?"], ["How many oranges?"]), 0)
        with self.assertRaises(AssertionError):
            verify_disjoint_questions(["How many  apples?"], ["how many apples?"])


if __name__ == "__main__":
    unittest.main()
