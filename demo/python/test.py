import os
import subprocess
import sys

import pytest

# Get all the demos in this folder
path = os.path.dirname(os.path.realpath(__file__))
demos = []
for file in os.listdir(path):
    if file.endswith(".py") and file.startswith("demo"):
        demos.append(file)


@pytest.mark.parametrize("demo", demos)
def test_demo(demo):
    if demo == "demo_numba_kernels.py":
        # Probe in a subprocess to keep Numba out of the pytest process
        # running under Valgrind.
        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys\n"
                "try:\n"
                "    import numba\n"
                "except ImportError as error:\n"
                "    print(error, file=sys.stderr)\n"
                "    sys.exit(77)\n",
            ],
            cwd=path,
            capture_output=True,
            text=True,
        )
        if probe.returncode == 77:
            pytest.skip(f"Numba is not available: {probe.stderr.strip()}")
        probe.check_returncode()
    ret = subprocess.run([sys.executable, demo], cwd=str(path), check=True)
    assert ret.returncode == 0
