"""Save the two-dimensional field coefficients and step histories."""

import csv
import json
import os
from pathlib import Path

import numpy as np

FIELD_NAMES = ("psi_re", "psi_im", "A", "E")


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(temporary), str(path))


def atomic_npz(path, fields, metadata):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    arrays = {name: field.vec.FV().NumPy().copy() for name, field in zip(FIELD_NAMES, fields)}
    if not all(np.isfinite(values).all() for values in arrays.values()):
        raise ValueError("Nonfinite field coefficients; checkpoint not committed")
    with temporary.open("wb") as stream:
        np.savez(stream, metadata=np.array(json.dumps(metadata, allow_nan=False)), **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(temporary), str(path))


def case_name(k, dt):
    return "k{}_dt{:g}".format(k, dt)


def checkpoint_metadata(path):
    with np.load(str(path), allow_pickle=False) as values:
        return json.loads(str(values["metadata"]))


def save_csv(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(str(temporary), str(path))
