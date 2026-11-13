"""Switch off C-RED's PDU outlet on mimir and verify it is off (power only)."""

import argparse
import sys

from dcs.cmd_scripts.power_cycle_camera import PDU_HOST, PDU_OUTLET, wait_for_outlet


def shutdown_cred():
    from asgard_alignment.PDU_telnet import AtenEcoPDU

    pdu = AtenEcoPDU(PDU_HOST)
    try:
        if not pdu.connect():
            raise RuntimeError(f"Could not connect to PDU at {PDU_HOST}")
        pdu.switch_outlet_status(PDU_OUTLET, "off")
        wait_for_outlet(pdu, "off")
    finally:
        pdu.close()


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    try:
        shutdown_cred()
    except KeyboardInterrupt:
        print("Interrupted; C-RED outlet state is unverified", file=sys.stderr)
        return 130
    except (RuntimeError, OSError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
