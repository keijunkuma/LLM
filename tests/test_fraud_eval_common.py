"""Unit tests for fraud_eval_common (stdlib only): python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fraud_eval_common import as_text, binary_metrics, extract_label, extract_text, norm_label  # noqa: E402


class NormLabelTest(unittest.TestCase):
    def test_values(self):
        cases = {
            "fraud": "fraud", "Normal": "normal", "非詐欺": "normal", "詐欺ではない": "normal",
            "特殊詐欺": "fraud", "non_fraud": "normal", 1: "fraud", 0: "normal",
            True: "fraud", False: "normal", "unknown": None, None: None, 2: None,
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(norm_label(value), expected)


class ExtractTest(unittest.TestCase):
    def test_conversation_turns(self):
        record = {"gold_label": "fraud", "conversation": [{"speaker": "A", "text": " もしもし "}, {"text": "はい"}]}
        self.assertEqual(extract_text(record, None), ("もしもし\nはい", "conversation"))
        self.assertEqual(extract_label(record, None), ("fraud", "gold_label"))

    def test_chat_messages_use_last_user_turn(self):
        record = {"messages": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "fraud"},
                               {"role": "user", "content": "q2"}]}
        self.assertEqual(extract_text(record, None), ("q2", "messages[user].content"))

    def test_nested_label_scan_is_opt_in(self):
        record = {"target": {"answer": "fraud"}}
        self.assertEqual(extract_label(record, None), (None, None))
        self.assertEqual(extract_label(record, None, scan_nested_values=True), ("fraud", "target"))

    def test_as_text_blank(self):
        self.assertIsNone(as_text("   "))
        self.assertIsNone(as_text([]))


class MetricsTest(unittest.TestCase):
    def test_confusion_matrix(self):
        rows = [
            {"gold": "fraud", "prediction": "fraud"},
            {"gold": "fraud", "prediction": None},
            {"gold": "normal", "prediction": "fraud"},
            {"gold": "normal", "prediction": "normal"},
        ]
        m = binary_metrics(rows)
        self.assertEqual((m["TP"], m["FN"], m["FP"], m["TN"], m["unknown_predictions"]), (1, 1, 1, 1, 1))
        self.assertAlmostEqual(m["accuracy"], 0.5)
        self.assertAlmostEqual(m["f1_fraud"], 0.5)

    def test_empty(self):
        self.assertEqual(binary_metrics([])["accuracy"], 0.0)


if __name__ == "__main__":
    unittest.main()
