import unittest
import pandas as pd

from cleaning_operations import remove_duplicate_rows, fill_missing_values, correct_numeric_type
from profiling_calculations import get_summary, get_column_profile, get_statistics


class TestDataCleanAI(unittest.TestCase):

    def test_remove_duplicates(self):
        df = pd.DataFrame({"age": [20, 20, 25]})
        self.assertEqual(len(remove_duplicate_rows(df)), 2)

    def test_fill_missing_values(self):
        df = pd.DataFrame({"age": [20, None, 30]})
        result = fill_missing_values(df, "Mean", "Mode")
        self.assertEqual(result.loc[1, "age"], 25)

    def test_numeric_conversion(self):
        df = pd.DataFrame({"weight": ["10 kg", "20 kg"]})
        result = correct_numeric_type(df, "weight", "kg")
        self.assertEqual(result["weight"].tolist(), [10, 20])

    def test_invalid_conversion(self):
        df = pd.DataFrame({"weight": ["invalid"]})
        with self.assertRaises(ValueError):
            correct_numeric_type(df, "weight", "kg")

    def test_summary(self):
        df = pd.DataFrame({"age": [20, 20, None]})
        result = get_summary(df)
        self.assertEqual(result["rows"], 3)
        self.assertEqual(result["missing"], 1)
        self.assertEqual(result["duplicates"], 1)

    def test_column_profile(self):
        df = pd.DataFrame({"age": [20, None]})
        result = get_column_profile(df)
        self.assertEqual(result.loc[0, "Missing %"], 50)

    def test_statistics(self):
        df = pd.DataFrame({"age": [20, 30, 40]})
        result = get_statistics(df)
        self.assertEqual(result.loc["age", "mean"], 30)


if __name__ == "__main__":
    unittest.main()
