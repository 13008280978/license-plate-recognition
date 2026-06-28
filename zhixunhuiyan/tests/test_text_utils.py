import unittest

from app.utils.text_utils import choose_best_plate, combine_plate_segments, normalize_plate_text


class TextUtilsTestCase(unittest.TestCase):
    def test_normalize_keeps_alphanumeric_body(self):
        self.assertEqual(normalize_plate_text("辽K0B0D0"), "辽K0B0D0")

    def test_normalize_removes_plate_separators(self):
        self.assertEqual(normalize_plate_text("吉F.2222E'"), "吉F2222E")

    def test_combine_prefix_and_suffix(self):
        self.assertEqual(combine_plate_segments("辽K", "K11119"), "辽K11119")

    def test_choose_best_plate_applies_new_energy_hint(self):
        text, confidence = choose_best_plate([("辽BFSGGGG", 0.3)])
        self.assertEqual(text, "辽BFS6666")
        self.assertGreater(confidence, 0.0)


if __name__ == "__main__":
    unittest.main()
