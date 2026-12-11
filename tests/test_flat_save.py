"""Register model-produced flats without access to the DM streams."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as onp

from dcs.cmd_scripts import flat_save


class FlatSaveTests(unittest.TestCase):
    def test_file_import_and_live_save_share_lab_archive(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            absolute = onp.full((12, 12), .42, dtype=onp.float32)
            absolute[[0, 0, 11, 11], [0, 11, 0, 11]] = 0.
            source = root / "export.npy"
            onp.save(source, absolute)
            with patch.object(flat_save, "base_pth", root / "flats"), patch.object(
                    flat_save, "read_dm_total", return_value=absolute * .9) as live:
                previous = flat_save.save_flat_for_beam(2, "lab")
                current = flat_save.save_flat_for_beam(2, "lab", source)
                live.assert_called_once_with(2)
                onp.testing.assert_array_equal(onp.load(current), absolute)
                self.assertEqual(onp.load(current).dtype, onp.float64)
                archived = current.parent / "archive" / previous.name
                onp.testing.assert_array_equal(onp.load(archived), absolute * .9)
                self.assertEqual(list(current.parent.glob("lab_*.npy")), [current])
                absolute[3, 5] = 1.1
                onp.save(source, absolute)
                with self.assertRaises(ValueError):
                    flat_save.save_flat_for_beam(2, "lab", source)
                self.assertEqual(list(current.parent.glob("lab_*.npy")), [current])

    def test_file_requires_one_beam(self):
        with patch("sys.argv", ["flat-save", "-1", "lab", "--file", "single.npy"]), patch("sys.stderr"):
            with self.assertRaises(SystemExit) as exc:
                flat_save.main()
        self.assertEqual(exc.exception.code, 2)
