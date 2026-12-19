"""BUG-91: on Windows mtram hangs in the first call that loads a DLL. The tools
import scipy (by fue.cast_us) when they are called, and a DLL loaded while the
server is reading stdin from the client's pipe waits forever: `load_pre`
never returned (the trial run of the P07, and the use test of atsw 2.2.0 on
windows-latest, 2026-12-19).

The hang itself shows only on Windows. What prevents it shows everywhere: that
when the server starts reading stdin, what the tools load is already loaded.
This starts mtram's `main()` with `FastMCP.run` replaced by a check of
`sys.modules`, so it runs on any platform.

Usage: python3 scripts/repro_bug91_windows_stdio.py   Exits 1 while open.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")

# what load_pre and the figures load when they are called
NEEDED = ["scipy.linalg._fblas", "scipy.optimize", "scipy.stats", "fue.cast_us"]

PROBE = f"""
import json, sys
sys.path.insert(0, {SRC!r})
sys.argv = ["mtram"]
from mcp.server.fastmcp import FastMCP
def run(self, *a, **k):
    print(json.dumps([m for m in {NEEDED!r} if m not in sys.modules]))
FastMCP.run = run
from drtran.mcp_server import main
main()
"""
r = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True,
                   stdin=subprocess.DEVNULL, timeout=300)
if r.returncode != 0:
    print(r.stderr[-2000:])
    sys.exit(2)
missing = json.loads(r.stdout.strip().splitlines()[-1])
print("not loaded when the server starts reading stdin:", ", ".join(missing) or "none")
sys.exit(1 if missing else 0)
