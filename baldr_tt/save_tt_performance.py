"""
Save telemetry when baldr is running in faint mode.
Also saves the settings at a slower rate (1 Hz) to a separate file.
"""

import base64
import datetime
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import time
import pathlib
import os
import sys
import fcntl

from dcs.ZMQutils import ZmqReq
from dcs.log_commit_ids import commit_header

LOCK_FILE_PATH = "/tmp/asg.baldr_tt_telem.lock"

ports = [
    6671,
    6672,
    6673,
    6674,
]

settings_to_log = [
    "flux_threshold",
    "focus_amp",
    "focus_offset",
    "gauss_hwidth",
    "hog",
    "hol",
    "px",
    "py",
    "servo_mode",
    "ttg",
    "ttl",
    "ttxo",
    "ttyo",
]


def acquire_process_lock(lock_path=LOCK_FILE_PATH):
    """Acquire a non-blocking process lock and record current PID in the lock file."""
    lock_file = open(lock_path, "a+")
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_file.close()
        raise RuntimeError(f"lock file is already locked: {lock_path}")

    lock_file.seek(0)
    lock_file.truncate()
    lock_file.write(f"{os.getpid()}\n")
    lock_file.flush()
    return lock_file


def get_zmq(port):
    while True:
        try:
            z = ZmqReq(f"tcp://192.168.100.2:{port}")
            print(f"[BTT Performance] Connected to server on port {port}")
            return z

        except Exception as e:
            print(
                f"[FT Performance] Could not connect to server: {e}. Retrying in 2s..."
            )
            time.sleep(2)


class BTTLogger:
    FIELDS = [
        "tx",
        "ty",
        "mx",
        "my",
    ]

    MODE_COUNT = 11

    def __init__(self, log_path, zmq_port, last_cnt):
        self.log_path = pathlib.Path(log_path)
        self.zmq_port = zmq_port
        self.last_cnt = last_cnt
        self.h_z = get_zmq(zmq_port)
        self.server_id = None
        self.basis = None

    def _attach(self):
        snapshot = self.h_z.send_payload("mode_file", is_str=True, decode_ascii=False)
        if not isinstance(snapshot, dict):
            raise ValueError(f"No mode file from BTT port {self.zmq_port}")
        basis = base64.b64decode("".join(snapshot["fits_base64"].split()), validate=True)
        if not basis:
            raise ValueError("Empty BTT mode file")
        if basis != self.basis:
            path = self.log_path
            if self.basis is not None or path.exists():
                stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
                path = path.with_name(path.stem.rsplit("_", 1)[0] + "_" + stamp + ".log")
            mode_path = path.with_name(path.name.replace("btt_performance_", "btt_modes_")).with_suffix(".fits")
            fields = ["time", *self.FIELDS, "servo_mode", "ho_est_valid"]
            fields.extend(f"{group}_{i}" for group in ("ho_est", "ho_cmd") for i in range(self.MODE_COUNT))
            header = commit_header() + f"# mode_file {mode_path.name}\n" + " ".join(fields) + "\n"
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                staging = pathlib.Path(tmp) / mode_path.name
                staging.write_bytes(basis)
                staging.replace(mode_path)
            with path.open("x") as f:
                f.write(header)
            self.log_path = path
            self.basis = basis
        self.server_id = snapshot["server_id"]
        self.last_cnt = 0

    def log_performance(self):
        if self.server_id is None:
            self._attach()
        data = self.h_z.send_payload(f"ttmet {self.last_cnt}", is_str=True, decode_ascii=False)
        if not isinstance(data, dict):
            raise ValueError(f"No telemetry from BTT port {self.zmq_port}")
        if data["server_id"] != self.server_id:
            self.server_id = None
            return
        rows = []
        timestamp = f"{time.time():.4f}"
        for i, tx in enumerate(data["tx"]):
            tt = (tx, data["ty"][i], data["mx"][i], data["my"][i])
            est, cmd = data["ho_est"][i], data["ho_cmd"][i]
            if len(est) != self.MODE_COUNT or len(cmd) != self.MODE_COUNT:
                raise ValueError("Unexpected BTT mode count")
            values = [timestamp if i == 0 else "prev"]
            values.extend("nan" if v is None else f"{v:.3f}" for v in tt)
            values.extend((str(data["servo_mode"][i]), str(data["ho_est_valid"][i])))
            values.extend("nan" if v is None else f"{v:.10g}" for v in (*est, *cmd))
            rows.append(" ".join(values) + "\n")
        if rows:
            with self.log_path.open("a") as f:
                f.writelines(rows)
        self.last_cnt = data["cnt"]


class BTTSettingLogger:
    """
    logs much slower, doesnt need to keep track of last count
    """

    def __init__(self, log_path, zmq_port):
        self.log_path = log_path
        self.zmq_port = zmq_port
        self.h_z = get_zmq(self.zmq_port)
        # Write header only if file is empty
        write_header = True
        try:
            with open(log_path, "r") as f_check:
                if f_check.read(1):
                    write_header = False
        except FileNotFoundError:
            pass

        if write_header:
            with open(log_path, "w") as f:
                f.write(commit_header())
                f.write("# timestamp " + " ".join(settings_to_log) + "\n")

    def log_settings(self):
        try:
            reply = self.h_z.send_payload("settings", is_str=True, decode_ascii=False)
        except Exception as e:
            print(
                f"[FT Performance] Lost connection to server: {e}. Reconnecting in 2s..."
            )
            time.sleep(2)
            self.h_z = get_zmq(self.zmq_port)
            return

        with open(self.log_path, "a") as f:
            timestamp = "{:.4f}".format(time.time())
            values = []
            for k in settings_to_log:
                v = reply.get(k)
                if isinstance(v, (list, np.ndarray)):
                    values.extend(
                        [
                            "{:.3f}".format(float(x) if x is not None else np.nan)
                            for x in v
                        ]
                    )
                else:
                    try:
                        values.append("{:.3f}".format(float(v)))
                    except Exception:
                        values.append(str(v))
            line = "{} {}".format(timestamp, " ".join(values))
            f.write(line + "\n")


def main():
    try:
        _instance_lock = acquire_process_lock()
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    cur_datetime = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    year_month_day = time.strftime("%Y%m%d", time.gmtime())
    pth = f"/data/{year_month_day}"
    pathlib.Path(pth).mkdir(parents=True, exist_ok=True)

    stop = threading.Event()

    def log_beam(beam, port):
        performance = BTTLogger(f"{pth}/btt_performance_beam{beam}_{cur_datetime}.log", port, 0)
        settings = BTTSettingLogger(f"{pth}/btt_beam{beam}_settings_{cur_datetime}.log", port)
        last_settings = time.monotonic()
        while not stop.is_set():
            try:
                performance.log_performance()
            except Exception as exc:
                print(f"[BTT beam {beam}] Performance logging failed: {exc}", flush=True)
                time.sleep(2)
            if time.monotonic() - last_settings >= 1:
                try:
                    settings.log_settings()
                except Exception as exc:
                    print(f"[BTT beam {beam}] Settings logging failed: {exc}", flush=True)
                last_settings = time.monotonic()

    with ThreadPoolExecutor(max_workers=len(ports)) as workers:
        try:
            list(workers.map(log_beam, range(1, len(ports) + 1), ports))
        finally:
            stop.set()


if __name__ == "__main__":
    main()
