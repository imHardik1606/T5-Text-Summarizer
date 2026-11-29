import unittest
from pathlib import Path

from evaluate_rouge import (
    read_split,
    restore_label_padding,
    validate_prediction_alignment,
    validate_split_isolation,
)


class EvaluationSanityTests(unittest.TestCase):
    def test_alignment_accepts_complete_ordered_predictions(self):
        validate_prediction_alignment(["a", "b"], ["a", "b"])

    def test_alignment_rejects_missing_or_duplicate_predictions(self):
        with self.assertRaises(ValueError):
            validate_prediction_alignment(["a", "b"], ["a"])
        with self.assertRaises(ValueError):
            validate_prediction_alignment(["a", "b"], ["a", "a"])

    def test_alignment_rejects_reordered_predictions(self):
        with self.assertRaises(ValueError):
            validate_prediction_alignment(["a", "b"], ["b", "a"])

    def test_restore_label_padding_replaces_minus_100(self):
        self.assertEqual(
            restore_label_padding([[8, -100, 1], [-100, 3, -100]], 0),
            [[8, 0, 1], [0, 3, 0]],
        )

    def test_repository_splits_are_complete_and_disjoint(self):
        repository_root = Path(__file__).parent
        train = read_split(repository_root / "data" / "samsum-train.csv")
        validation = read_split(repository_root / "data" / "samsum-validation.csv")
        test = read_split(repository_root / "data" / "samsum-test.csv")
        validate_split_isolation(train, validation, test)
        self.assertEqual(len(test), 819)


if __name__ == "__main__":
    unittest.main()
