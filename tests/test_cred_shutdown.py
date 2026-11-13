"""Offline C-RED power-off checks; no instrument connections."""

import io
import sys
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from types import ModuleType
from unittest.mock import Mock, call, patch

from dcs.cmd_scripts import cred_shutdown, power_cycle_camera


class CredShutdownTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.output = io.StringIO()
        self.errors = io.StringIO()
        stack.enter_context(redirect_stdout(self.output))
        stack.enter_context(redirect_stderr(self.errors))
        stack.enter_context(patch.object(sys, "argv", ["cred-shutdown"]))

        self.pdu = Mock(
            spec=["connect", "switch_outlet_status", "read_outlet_status", "close"]
        )
        self.pdu.connect.return_value = True
        self.pdu.read_outlet_status.return_value = "off"
        self.pdu_class = Mock(return_value=self.pdu)
        module = ModuleType("asgard_alignment.PDU_telnet")
        module.AtenEcoPDU = self.pdu_class
        stack.enter_context(patch.dict(sys.modules, {module.__name__: module}))

        self.now = 0
        stack.enter_context(
            patch.object(power_cycle_camera.time, "monotonic", side_effect=lambda: self.now)
        )
        stack.enter_context(
            patch.object(power_cycle_camera.time, "sleep", side_effect=self.advance_time)
        )

    def advance_time(self, seconds):
        self.now += seconds

    def test_switches_only_outlet_six_off_and_waits_for_verification(self):
        self.pdu.read_outlet_status.side_effect = ["on", "pending", "off"]

        self.assertEqual(cred_shutdown.main(), 0)

        self.pdu_class.assert_called_once_with("192.168.100.11")
        self.assertEqual(
            self.pdu.mock_calls,
            [
                call.connect(),
                call.switch_outlet_status(6, "off"),
                call.read_outlet_status(6),
                call.read_outlet_status(6),
                call.read_outlet_status(6),
                call.close(),
            ],
        )
        self.assertIn("PDU outlet 6: off", self.output.getvalue())

    def test_already_off_succeeds(self):
        self.assertEqual(cred_shutdown.main(), 0)
        self.pdu.switch_outlet_status.assert_called_once_with(6, "off")
        self.pdu.read_outlet_status.assert_called_once_with(6)
        self.pdu.close.assert_called_once()

    def test_failed_login_does_not_switch_or_read(self):
        self.pdu.connect.return_value = False

        self.assertEqual(cred_shutdown.main(), 1)

        self.assertEqual(self.pdu.mock_calls, [call.connect(), call.close()])
        self.assertIn("Could not connect to PDU", self.errors.getvalue())

    def test_unverified_status_times_out_without_reporting_success(self):
        for status in ("on", "", "unknown"):
            with self.subTest(status=status):
                self.pdu.reset_mock()
                self.pdu.read_outlet_status.return_value = status

                self.assertEqual(cred_shutdown.main(), 1)

                self.pdu.switch_outlet_status.assert_called_once_with(6, "off")
                self.pdu.close.assert_called_once()
                self.assertIn(f"last status: {status!r}", self.errors.getvalue())
                self.assertNotIn("PDU outlet 6: off", self.output.getvalue())

    def test_connection_error_closes_pdu(self):
        self.pdu.switch_outlet_status.side_effect = OSError("connection lost")

        self.assertEqual(cred_shutdown.main(), 1)

        self.pdu.close.assert_called_once()
        self.assertIn("connection lost", self.errors.getvalue())

    def test_interruption_closes_pdu_without_restoring_power(self):
        self.pdu.read_outlet_status.side_effect = KeyboardInterrupt

        self.assertEqual(cred_shutdown.main(), 130)

        self.pdu.switch_outlet_status.assert_called_once_with(6, "off")
        self.pdu.close.assert_called_once()
        self.assertIn("unverified", self.errors.getvalue())

    def test_help_does_not_require_pdu_dependency_or_connect(self):
        with (
            patch.object(sys, "argv", ["cred-shutdown", "--help"]),
            patch.dict(sys.modules, {"asgard_alignment.PDU_telnet": None}),
            self.assertRaises(SystemExit) as exit_result,
        ):
            cred_shutdown.main()

        self.assertEqual(exit_result.exception.code, 0)
        self.pdu_class.assert_not_called()

    def test_missing_pdu_dependency_returns_failure(self):
        with patch.dict(sys.modules, {"asgard_alignment.PDU_telnet": None}):
            self.assertEqual(cred_shutdown.main(), 1)
        self.pdu_class.assert_not_called()
        self.assertIn("ERROR:", self.errors.getvalue())


if __name__ == "__main__":
    unittest.main()
