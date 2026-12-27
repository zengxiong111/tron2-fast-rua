"""Temporary CLI selection shared with the Mani-Sim OEM scene builder."""

import os
from contextlib import contextmanager


def camera_option(parser):
    parser.add_argument(
        "--camera-bundle",
        help="Deployment calibration_bundle.json or 'nominal' to disable measured calibration",
    )


@contextmanager
def camera_selection(value):
    key = "TRON2_CAMERA_BUNDLE"
    old = os.environ.get(key)
    if value is not None:
        os.environ[key] = value
    try:
        yield
    finally:
        if value is not None:
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
