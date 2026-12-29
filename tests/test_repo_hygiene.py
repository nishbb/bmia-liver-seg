"""No imaging data, weights or credentials may be tracked. See DATA.md."""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = re.compile(r"\.(nii|nii\.gz|mha|mhd|nrrd|dcm|npy|npz|pt|pth|ckpt|zip)$|(^|/)(kaggle\.json|\.env)$", re.I)


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")


def test_no_data_or_weights_anywhere_in_history():
    names = set(_git("log", "--all", "--name-only", "--pretty=format:").split("\n"))
    names |= set(_git("ls-files").split("\n"))
    assert not sorted(n for n in names if FORBIDDEN.search(n))


def test_no_large_files_tracked():
    big = [f for f in _git("ls-files").splitlines()
           if (ROOT / f).is_file() and (ROOT / f).stat().st_size > 500_000]
    assert not big
