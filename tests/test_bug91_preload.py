"""BUG-91: what the tools load (a DLL) is loaded before mtram reads stdin."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def test_lo_que_cargan_las_herramientas_esta_cargado_al_leer_stdin():
    pytest.importorskip("mcp")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts",
                                                     "repro_bug91_windows_stdio.py")],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL,
                       timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
