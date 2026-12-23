import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipelines.checkpoint_training import feature_columns, prepare_matrix


class CheckpointTrainingTest(unittest.TestCase):
    def test_checkpoint_excludes_equal_later_and_missing_station_measurements(self):
        columns = ["L0_S0_F0", "L2_S27_F0", "L3_S29_F0", "L3_S33_F0", "L3_S37_F0", "L3_S41_F0"]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            numeric, dates = root / "numeric.csv", root / "dates.csv"
            with numeric.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["Id", *columns, "Response"])
                for part in range(10):
                    writer.writerow([part, *[part * 10 + index for index in range(6)], part % 2])
            with dates.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["Id", "L0_S0_D0", "L2_S27_D0", "L3_S29_D0", "L3_S29_D1",
                                 "L3_S33_D0", "L3_S37_D0", "L3_S41_D0"])
                for part in reversed(range(10)):
                    start = part * 100
                    writer.writerow([part, start + 5, start + 10, start + 10, start + 12,
                                     "" if part == 9 else start + 20, "", ""])

            entry, entry_labels, entry_split = prepare_matrix(numeric, dates, "l3_entry", columns[:2], root)
            np.testing.assert_equal(entry[3], [30, np.nan])
            np.testing.assert_equal(entry_labels, np.arange(10) % 2)
            self.assertEqual(entry_split["valid_time_rows"], 10)
            del entry

            middle, middle_labels, middle_split = prepare_matrix(numeric, dates, "l3_mid", columns, root)
            np.testing.assert_equal(middle[3], [30, 31, 32, np.nan, np.nan, np.nan])
            np.testing.assert_equal(middle_labels, np.arange(9) % 2)
            self.assertEqual(middle_split["valid_time_rows"], 9)
            del middle

    def test_serving_schemas_are_kept_in_raw_column_order(self):
        entry = feature_columns("l3_entry")
        middle = feature_columns("l3_mid")
        self.assertEqual((len(entry), len(middle)), (723, 968))
        self.assertEqual(entry, [name for name in middle if not name.startswith("L3_")])
