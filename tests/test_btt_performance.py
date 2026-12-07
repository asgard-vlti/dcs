"""Offline checks for per-beam telemetry provenance and numeric precision."""

import base64
import pathlib
import tempfile
import unittest
from unittest.mock import Mock, patch

from baldr_tt import save_tt_performance as telemetry


class BTTPerformanceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = pathlib.Path(folder.name) / "btt_performance_beam1_20261207T010203.log"
        self.socket = Mock()
        with patch.object(telemetry, "get_zmq", return_value=self.socket):
            self.logger = telemetry.BTTLogger(self.path, 6671, 0)
        header = patch.object(telemetry, "commit_header", return_value="# test\n")
        header.start()
        self.addCleanup(header.stop)

    def test_snapshot_failure_and_restart_with_changed_basis(self):
        first = {"server_id": "first", "fits_base64": base64.b64encode(b"first basis").decode()}
        second = {"server_id": "second", "fits_base64": base64.b64encode(b"second basis").decode()}
        batch = dict(tx=[1.0], ty=[2.0], mx=[3.0], my=[4.0], servo_mode=[1],
                     ho_est_valid=[0], ho_est=[[None] * 11], ho_cmd=[[1.23456789e-8] * 11],
                     cnt=1, server_id="first")
        restarted = dict(batch, server_id="second")
        self.socket.send_payload.side_effect = [None, first, batch, restarted, second, restarted]
        with self.assertRaises(ValueError):
            self.logger.log_performance()
        self.assertFalse(self.path.exists())
        self.logger.log_performance()
        columns, row = self.path.read_text().splitlines()[-2:]
        values = dict(zip(columns.split(), row.split()))
        self.assertEqual(values["ho_est_0"], "nan")
        self.assertEqual(float(values["ho_cmd_10"]), 1.23456789e-8)
        self.assertEqual(self.path.with_name("btt_modes_beam1_20261207T010203.fits").read_bytes(),
                         b"first basis")
        self.logger.log_performance()
        self.logger.log_performance()
        self.assertNotEqual(self.path, self.logger.log_path)
        self.assertEqual(len(self.path.read_text().splitlines()), 4)
        mode_name = self.logger.log_path.read_text().splitlines()[1].split()[-1]
        self.assertEqual(self.path.with_name(mode_name).read_bytes(), b"second basis")
