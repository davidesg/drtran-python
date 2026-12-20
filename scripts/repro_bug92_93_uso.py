"""BUG-92 and BUG-93, found by the use test of atsw (art-python,
docs/ESTUDIO-prueba-de-uso.md, findings 1 and 8).

BUG-92: mtram announces the version of the mcp library in `initialize`
(serverInfo.version = 1.30.0), not drtran's.
BUG-93: `write_inp` fails when the destination folder does not exist
("No such file or directory") instead of creating it.

Usage: python3 scripts/repro_bug92_93_uso.py   Exits 1 while either is open.
"""
import os
import sys
import tempfile
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
warnings.filterwarnings("ignore")
import drtran                      # noqa: E402
import drtran.mcp_server as M      # noqa: E402

D = os.path.join(HERE, "..", "tests", "data", "p07")
ES = os.path.join(D, "es_cpi_m10_clase.pre")
WTI = os.path.join(D, "wti_ar1_clase.pre")

abiertos = []
v = M.mcp._mcp_server.create_initialization_options().server_version
print(f"BUG-92  serverInfo.version = {v}; drtran.__version__ = {drtran.__version__}")
if v != drtran.__version__:
    abiertos.append("BUG-92")

M.load_pre("RT", f"{ES},{WTI}", check=False)
M.set_network("RT", '[{"out":0,"inp":1,"b":0,"r":0,"s":0}]')
M.estimate("RT")
dest = os.path.join(tempfile.mkdtemp(), "no", "existe")
try:
    M.write_inp("RT", outdir=dest)
    print(f"BUG-93  write_inp into a new folder: written, {sorted(os.listdir(dest))}")
except OSError as e:
    print(f"BUG-93  write_inp into a new folder: {e}")
    abiertos.append("BUG-93")

print("open: " + (", ".join(abiertos) or "none"))
sys.exit(1 if abiertos else 0)
