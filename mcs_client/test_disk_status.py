import datetime
import os
import pathlib
import tempfile
import unittest
from unittest.mock import Mock, patch

from mcs_client.disk_status import (
    CRED1_STREAMS,
    CRED1_WRITE_LIMIT_S,
    DM_STREAM,
    DM_WRITE_LIMIT_S,
    DiskSavingMonitor,
)
from mcs_client.mcs_client import MCSServer, Watchdog


class DiskSavingMonitorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name)
        self.now = 1_700_000_000.0
        self.ps_output = ""
        self.monitor = DiskSavingMonitor(
            self.root, process_list=lambda: self.ps_output, clock=lambda: self.now
        )

    def _writer(self, name, pid=100, elapsed=60):
        return f"{pid} {elapsed} /home/asg/.conda/envs/asgard/bin/{name}"

    def _write_log(self, prefix, age=0.5, started=None, data=True):
        started = self.now - 60 if started is None else started
        day = datetime.datetime.fromtimestamp(
            started, datetime.timezone.utc
        ).strftime("%Y%m%d")
        stamp = datetime.datetime.fromtimestamp(
            started + 1, datetime.timezone.utc
        ).strftime("%Y%m%dT%H%M%S")
        directory = self.root / day
        directory.mkdir(exist_ok=True)
        path = directory / f"{prefix}{stamp}.log"
        header = "# timestamp data\n" if prefix.startswith("ft_") else "time tx\n"
        path.write_text(header + ("1700000000.0 1.0\n" if data else ""))
        os.utime(path, (self.now - age, self.now - age))
        return path

    def _dm_status(self, mode=1, started=None):
        return {
            "mode": mode,
            "started_unix_s": self.now - 60 if started is None else started,
        }

    def _write_dm(self, age=0.5, data=b"FITS data"):
        written = datetime.datetime.fromtimestamp(
            self.now - age, datetime.timezone.utc
        )
        directory = self.root / written.strftime("%Y%m%d")
        directory.mkdir(exist_ok=True)
        path = directory / f"dms_T{written:%H:%M:%S}.fits"
        path.write_bytes(data)
        os.utime(path, (self.now - age, self.now - age))
        return path

    def test_dm_requires_nonempty_file_from_current_save_session(self):
        save_status = self._dm_status()
        check = self.monitor.collect(save_status)["dm"]["checks"][DM_STREAM]
        self.assertEqual(check["state"], "stale")
        self.assertIn("no nonempty DM FITS", check["detail"])

        path = self._write_dm(data=b"")
        self.assertEqual(self.monitor.collect(save_status)["dm"]["state"], "red")
        path.write_bytes(b"FITS data")
        os.utime(path, (self.now - 0.5, self.now - 0.5))
        self.assertEqual(self.monitor.collect(save_status)["dm"]["state"], "green")
        self.assertEqual(
            self.monitor.collect(self._dm_status(mode=0))["dm"]["state"], "red"
        )

        self.now += DM_WRITE_LIMIT_S
        self.assertEqual(self.monitor.collect(save_status)["dm"]["state"], "red")
        self.assertEqual(
            self.monitor.collect(self._dm_status(mode=0))["dm"]["checks"][DM_STREAM][
                "detail"
            ],
            "save mode off",
        )

        self.now -= DM_WRITE_LIMIT_S
        self.assertEqual(
            self.monitor.collect(self._dm_status(started=self.now - 0.1))["dm"][
                "state"
            ],
            "red",
        )

    def test_dm_previous_utc_day_and_unavailable_mode(self):
        midnight = datetime.datetime(2026, 10, 6, tzinfo=datetime.timezone.utc)
        self.now = midnight.timestamp() + 5
        self._write_dm(age=8)
        self.assertEqual(
            self.monitor.collect(self._dm_status(started=self.now - 20))["dm"][
                "state"
            ],
            "green",
        )
        self.assertEqual(
            self.monitor.collect(self._dm_status(started=self.now - 3))["dm"][
                "state"
            ],
            "red",
        )
        self.assertIsNone(self.monitor.collect()["dm"]["mode"])
        self.assertIsNone(self.monitor.collect({"mode": 1})["dm"]["mode"])

    def test_dm_new_empty_file_does_not_hide_recent_complete_file(self):
        self._write_dm(age=3.0)
        self.assertEqual(self.monitor.collect(self._dm_status())["dm"]["state"], "green")
        self._write_dm(age=0.5, data=b"")
        self.assertEqual(self.monitor.collect(self._dm_status())["dm"]["state"], "green")

    def test_dm_disk_error_cannot_be_verified(self):
        self._write_dm()
        with patch("mcs_client.disk_status.os.scandir", side_effect=PermissionError("denied")):
            group = self.monitor._dm_group(self.now, self._dm_status())
        self.assertIsNone(group["mode"])
        self.assertIn("denied", group["detail"])

    def test_all_fresh_and_partial_tt(self):
        self.ps_output = "\n".join(
            [self._writer("save-ft-performance"), self._writer("save-tt-performance", 101)]
        )
        self._write_log("ft_performance_")
        self._write_log("ft_settings_")
        for beam in range(1, 5):
            self._write_log(f"btt_performance_beam{beam}_", age=3 if beam == 2 else 0.5)
            self._write_log(f"btt_beam{beam}_settings_")
        status = self.monitor.collect()
        self.assertEqual(status["cred1"]["state"], "red")
        self.assertEqual(status["ft_performance"]["state"], "green")
        self.assertEqual(status["ft_settings"]["state"], "green")
        self.assertEqual(status["tt_performance"]["state"], "yellow")
        self.assertEqual(status["tt_performance"]["checks"]["beam2"]["state"], "stale")
        self.assertEqual(status["tt_settings"]["state"], "green")

    def test_settings_freshness_and_missing_beam(self):
        self.ps_output = "\n".join(
            [self._writer("save-ft-performance"), self._writer("save-tt-performance", 101)]
        )
        self._write_log("ft_settings_", age=2.9)
        for beam in range(1, 4):
            self._write_log(f"btt_beam{beam}_settings_", age=3.0 if beam == 2 else 0.5)
        status = self.monitor.collect()
        self.assertEqual(status["ft_settings"]["state"], "green")
        self.assertEqual(status["ft_settings"]["checks"]["ft_settings"]["limit_s"], 3.0)
        self.assertEqual(status["tt_settings"]["state"], "yellow")
        self.assertEqual(status["tt_settings"]["checks"]["beam2"]["state"], "stale")
        self.assertEqual(
            status["tt_settings"]["checks"]["beam4"]["detail"], "log file missing"
        )
        self.now += 0.1
        self.assertEqual(self.monitor.collect()["ft_settings"]["state"], "red")

    def test_settings_header_only_log_and_restart(self):
        self.ps_output = self._writer("save-ft-performance")
        old_log = self._write_log("ft_settings_", data=False)
        check = self.monitor.collect()["ft_settings"]["checks"]["ft_settings"]
        self.assertEqual(check["state"], "stale")
        self.assertEqual(check["detail"], "no data rows")

        with old_log.open("a") as stream:
            stream.write("1700000000.0 1.0\n")
        os.utime(old_log, (self.now - 0.5, self.now - 0.5))
        self.assertEqual(self.monitor.collect()["ft_settings"]["state"], "green")

        self.ps_output = self._writer("save-ft-performance", pid=200, elapsed=5)
        check = self.monitor.collect()["ft_settings"]["checks"]["ft_settings"]
        self.assertEqual(check["state"], "stale")
        self.assertEqual(check["detail"], "log file missing")
        self.now += 5.1
        self._write_log("ft_settings_", started=self.now - 5)
        self.assertEqual(self.monitor.collect()["ft_settings"]["state"], "green")

    def test_camera_files_control_status_and_age_out(self):
        self.assertEqual(self.monitor.collect()["cred1"]["state"], "red")
        day = datetime.datetime.fromtimestamp(
            self.now, datetime.timezone.utc
        ).strftime("%Y%m%d")
        directory = self.root / day
        directory.mkdir()
        for stream in CRED1_STREAMS:
            path = directory / f"{stream}_T12:00:00.000.fits"
            path.write_bytes(b"FITS data")
            os.utime(path, (self.now - 0.5, self.now - 0.5))
            if stream == "baldr1":
                self.assertEqual(
                    self.monitor.collect()["cred1"]["state"], "yellow"
                )
        self.assertEqual(self.monitor.collect()["cred1"]["state"], "green")
        self.now += CRED1_WRITE_LIMIT_S
        self.assertEqual(self.monitor.collect()["cred1"]["state"], "red")

        saved_at = self.now - CRED1_WRITE_LIMIT_S - 0.5
        for fps, limit_s in ((100, 55), (250, 25), (500, 15), (1000, 10), (2000, 10)):
            with self.subTest(fps=fps):
                self.now = saved_at + limit_s - 0.1
                status = self.monitor.collect(camera_fps=fps)["cred1"]
                self.assertEqual(status["state"], "green")
                self.assertTrue(
                    all(check["limit_s"] == limit_s for check in status["checks"].values())
                )
                self.now = saved_at + limit_s
                self.assertEqual(
                    self.monitor.collect(camera_fps=fps)["cred1"]["state"], "red"
                )

    def test_invalid_camera_fps_keeps_default_write_limit(self):
        saved = {stream: self.now - 11 for stream in CRED1_STREAMS}
        with patch.object(self.monitor, "_cred1_file_times", return_value=saved):
            for fps in (None, 0, -100, float("nan"), float("inf"), "100", True):
                with self.subTest(fps=fps):
                    status = self.monitor.collect(camera_fps=fps)["cred1"]
                    self.assertEqual(status["state"], "red")
                    self.assertTrue(
                        all(
                            check["limit_s"] == CRED1_WRITE_LIMIT_S
                            for check in status["checks"].values()
                        )
                    )

    def test_missing_writer_and_camera_files_are_red(self):
        status = self.monitor.collect()
        self.assertTrue(all(group["state"] == "red" for group in status.values()))
        self.assertEqual(
            status["ft_performance"]["checks"]["ft_performance"]["detail"],
            "writer not running",
        )
        self.assertEqual(
            status["ft_settings"]["checks"]["ft_settings"]["detail"],
            "writer not running",
        )
        self.assertEqual(
            status["tt_settings"]["checks"]["beam1"]["detail"],
            "writer not running",
        )

    def test_header_only_log_is_not_a_write(self):
        self.ps_output = self._writer("save-ft-performance")
        self._write_log("ft_performance_", data=False)
        check = self.monitor.collect()["ft_performance"]["checks"][
            "ft_performance"
        ]
        self.assertEqual(check["state"], "stale")
        self.assertEqual(check["detail"], "no data rows")

    def test_tt_log_updates_after_commit_headers_and_first_data_row(self):
        self.ps_output = self._writer("save-tt-performance")
        logs = [
            self._write_log(f"btt_performance_beam{beam}_", data=False)
            for beam in range(1, 5)
        ]
        for path in logs:
            path.write_text(
                "# dcs commit: abc\n"
                "# asgard-alignment commit: def\n"
                "time tx ty mx my\n"
            )
        self.assertEqual(
            self.monitor.collect()["tt_performance"]["checks"]["beam1"]["detail"],
            "no data rows",
        )
        for path in logs:
            with path.open("a") as stream:
                stream.write("1700000000.0 1.0 2.0 3.0 4.0\n")
            os.utime(path, (self.now - 0.5, self.now - 0.5))
        self.assertEqual(
            self.monitor.collect()["tt_performance"]["state"],
            "green",
        )

    def test_concurrent_write_just_after_check_start_is_fresh(self):
        self.ps_output = self._writer("save-ft-performance")
        self._write_log("ft_performance_", age=-0.1)
        self.assertEqual(
            self.monitor.collect()["ft_performance"]["state"],
            "green",
        )

    def test_restart_discovers_new_file(self):
        self.ps_output = self._writer("save-ft-performance", pid=100)
        self._write_log("ft_performance_", age=10)
        self.assertEqual(self.monitor.collect()["ft_performance"]["state"], "red")
        self.ps_output = self._writer("save-ft-performance", pid=200, elapsed=5)
        stamp = datetime.datetime.fromtimestamp(
            self.now - 4, datetime.timezone.utc
        ).strftime("%Y%m%dT%H%M%S")
        day = stamp[:8]
        path = self.root / day / f"ft_performance_{stamp}.log"
        path.write_text("# timestamp data\n1700000000.0 1.0\n")
        os.utime(path, (self.now - 0.5, self.now - 0.5))
        self.assertEqual(
            self.monitor.collect()["ft_performance"]["state"],
            "green",
        )

    def test_restart_does_not_credit_previous_process_write(self):
        self.ps_output = self._writer("save-ft-performance", pid=100)
        self._write_log("ft_performance_", age=0.5)
        self.assertEqual(
            self.monitor.collect()["ft_performance"]["state"],
            "green",
        )
        self.ps_output = self._writer("save-ft-performance", pid=200, elapsed=5)
        self.assertEqual(
            self.monitor.collect()["ft_performance"]["state"],
            "red",
        )

    def test_mcs_disk_status_request_is_separate_from_status(self):
        class Reply:
            payload = None

            def send_payload(self, payload, log_payload=True):
                self.payload = payload

        server = MCSServer.__new__(MCSServer)
        server.z = Reply()
        server.watchdog = type(
            "FakeWatchdog", (), {"collect_disk_status": lambda self: {"cred1": "ok"}}
        )()
        server.data = {"old": "value"}
        server.handle_message("disk_status")
        self.assertEqual(server.z.payload, {"cred1": "ok"})
        self.assertEqual(server.data, {})

    def test_disk_status_queries_dm_save_mode_and_camera_fps(self):
        watchdog = Watchdog.__new__(Watchdog)
        watchdog.disk_monitor = Mock()
        watchdog.disk_monitor.collect.return_value = {"dm": "files"}
        watchdog.dm_save_client = Mock()
        watchdog.watchdog_servers = {"CRED1": Mock()}
        watchdog._watchdog_lazy_pirate_status = Mock(
            return_value=("running", "open", '{"fps": 250.0}')
        )
        save_status = self._dm_status()
        watchdog.dm_save_client.send_payload.return_value = save_status
        self.assertEqual(watchdog.collect_disk_status(), {"dm": "files"})
        watchdog.disk_monitor.collect.assert_called_once_with(
            dm_save_status=save_status, camera_fps=250.0
        )
        watchdog._watchdog_lazy_pirate_status.assert_called_once_with(
            "CRED1", watchdog.watchdog_servers["CRED1"]
        )
        watchdog.dm_save_client.send_payload.assert_called_once_with(
            "get_save_status", is_str=True
        )

        watchdog.dm_save_client.send_payload.return_value = None
        watchdog.collect_disk_status()
        watchdog.dm_save_client.reconnect.assert_called_once_with()
        watchdog.disk_monitor.collect.assert_called_with(
            dm_save_status=None, camera_fps=250.0
        )

        for reply in ('{"fps": 100}', "no-reply", "{}", "null", "[]"):
            with self.subTest(reply=reply):
                watchdog._watchdog_lazy_pirate_status.return_value = (
                    "running", "open", reply
                )
                watchdog.collect_disk_status()
                watchdog.disk_monitor.collect.assert_called_with(
                    dm_save_status=None,
                    camera_fps=100 if reply == '{"fps": 100}' else None,
                )

    def test_log_from_previous_utc_day_remains_visible(self):
        midnight = datetime.datetime(2026, 10, 6, tzinfo=datetime.timezone.utc)
        self.now = midnight.timestamp() + 30
        self.ps_output = self._writer("save-ft-performance", elapsed=120)
        self._write_log("ft_performance_", started=self.now - 120)
        self.assertEqual(
            self.monitor.collect()["ft_performance"]["state"],
            "green",
        )


if __name__ == "__main__":
    unittest.main()
