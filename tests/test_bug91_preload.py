"""BUG-91: what the tools load (a DLL) is loaded before mtram reads stdin.
On the package that is imported (the wheel too): the repro,
scripts/repro_bug91_windows_stdio.py, checks the same on src/."""
import json
import os
import subprocess
import sys

import pytest

NEEDED = ["scipy.linalg._fblas", "scipy.optimize", "scipy.stats", "fue.cast_us"]
PROBE = f"""
import json, sys
sys.argv = ["mtram"]
from mcp.server.fastmcp import FastMCP
def run(self, *a, **k):
    print(json.dumps([m for m in {NEEDED!r} if m not in sys.modules]))
FastMCP.run = run
from drtran.mcp_server import main
main()
"""


def test_lo_que_cargan_las_herramientas_esta_cargado_al_leer_stdin():
    pytest.importorskip("mcp")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    r = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True,
                       stdin=subprocess.DEVNULL, timeout=300, env=env)
    assert r.returncode == 0, r.stderr[-2000:]
    assert json.loads(r.stdout.strip().splitlines()[-1]) == []
