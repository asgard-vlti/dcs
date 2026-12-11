import pathlib
import numpy as np
from tempfile import TemporaryDirectory
from fcntl import flock, LOCK_EX
import argparse
import datetime

base_pth = pathlib.Path("~/.config/DM_flats/")

categories = [
    "lab",
    "night-standard",
    "night-faint",
    "test",
]

file_naming_format = "{category}_{timestamp}.npy"
valid_beam_ids = [1, 2, 3, 4]


def read_dm_total(beam_idx):
    from xaosim.shmlib import shm

    s = shm(f"/dev/shm/dm{beam_idx}.im.shm", nosem=False)
    return s.get_data()


def push_to_archive(pth, file):
    # move the file from path/file to path/archive/file
    archive_pth = pth / "archive"
    archive_pth.mkdir(parents=True, exist_ok=True)
    file.rename(archive_pth / file.name)


def save_flat_for_beam(beam_id, category, file=None):
    if file is None:
        dm_shape = read_dm_total(beam_id)
    else:
        with pathlib.Path(file).open("rb") as stream:
            dm_shape = np.load(stream, allow_pickle=False)
        if not isinstance(dm_shape, np.ndarray) or dm_shape.shape != (12, 12) or dm_shape.dtype.kind not in "fiu":
            raise ValueError(f"{file}: expected a numeric 12x12 absolute DM command")
        if not np.isfinite(dm_shape).all() or np.any((dm_shape < 0) | (dm_shape > 1)):
            raise ValueError(f"{file}: DM commands must be finite and in [0, 1]")
        if np.any(dm_shape[[0, 0, 11, 11], [0, 11, 0, 11]] != 0):
            raise ValueError(f"{file}: the four missing DM corners must be zero")
        # flat-load copies native double bytes directly into the DM channel.
        dm_shape = dm_shape.astype(np.float64, copy=False)

    # Create the directory for the beam if it doesn't exist
    beam_pth = base_pth.expanduser() / f"beam{beam_id}"
    beam_pth.mkdir(parents=True, exist_ok=True)

    with (beam_pth / ".flat-save.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        file_pth = beam_pth / file_naming_format.format(category=category, timestamp=timestamp)
        with TemporaryDirectory(dir=beam_pth) as staging:
            pending = pathlib.Path(staging) / file_pth.name
            np.save(pending, dm_shape)
            pending.replace(file_pth)
        print(f"Saved DM shape for beam {beam_id} to {file_pth}")
        for older in beam_pth.glob(f"{category}_*.npy"):
            if older != file_pth:
                push_to_archive(beam_pth, older)
                print(f"Moved old file {older} to archive.")
    return file_pth


def main():
    parser = argparse.ArgumentParser(
        description="Save the current DM shape to a flat file."
    )
    parser.add_argument(
        "beam_id",
        type=int,
        choices=[-1, *valid_beam_ids],
        help="The beam ID of the DM to save (1-4), or -1 to save all beams.",
    )
    parser.add_argument(
        "category",
        type=str,
        choices=categories,
        help="The category to save the flat under.",
    )
    parser.add_argument("--file", type=pathlib.Path,
                        help="Register an absolute 12x12 .npy flat for one beam from disk.")
    args = parser.parse_args()
    if args.file is not None and args.beam_id == -1:
        parser.error("--file requires one beam (1-4)")

    beam_ids_to_save = valid_beam_ids if args.beam_id == -1 else [args.beam_id]
    for beam_id in beam_ids_to_save:
        save_flat_for_beam(beam_id, args.category, args.file)
