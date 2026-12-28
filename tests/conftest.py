"""Shared test helpers."""
import platform
import subprocess

import pytest

RECORDING_MACHINE = "MacBookPro14,2"   # the Intel MacBook Pro (i7-7567U) that fitted and stored the release results


def machine_model() -> str:
    """The Mac model name from sysctl, or the empty string on any other system."""
    if platform.system() != "Darwin":
        return ""
    try:
        return subprocess.run(["sysctl", "-n", "hw.model"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


only_on_recording_machine = pytest.mark.skipif(
    machine_model() != RECORDING_MACHINE,
    reason=f"compares with results stored on {RECORDING_MACHINE}; scikit-learn's solver and the BLAS library give "
           "different last digits on other processors (checked on an Apple M2 and on x86 Linux, 28 December 2026)")
