"""BUG-90: with a fixed window and a later forecast origin (`-estwin E -O g`,
and `-O -1` = the current end of the data, the real-time mode) the port
forecast the fit's own cast -- the WINDOW -- and printed that path under the
origin's dates, integrated on the origin's levels. The C rebuilds the
stationary series at the origin and forecasts from there with the window's
parameters and scale (`transfer_forecast(x, ..., varma1.sigma2)`).

Signature: the PERIOD variations of `-estwin 180 -O -1` are those of
`-estwin 180` (origin 180), 35 months earlier. And the aggregate (`-a`) left
from the window end too.

C reference on these two files (atsw-gui main 78fdaef, `-b 0 -estwin 180 -O -1 -f 4`):
WTI 1/2020 = 60.94, period +1.76; aggregate IPC_ES + WTI, l = 1: sd 4.7069.

Usage: python3 scripts/repro_bug90_origen_con_ventana.py   Exits 1 while open.
"""
import os
import re
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from drtran.cli import main   # noqa: E402

DATA = os.path.join(HERE, "..", "tests", "data", "passthrough")
tmp = tempfile.mkdtemp()
for f in ("IPC_ES_cadena.pre", "WTI_autonomo.pre"):
    shutil.copy(os.path.join(DATA, f), tmp)
with open(os.path.join(tmp, "agg.txt"), "w") as fh:
    fh.write("SUMA = + IPC_ES + WTI\n")
cwd = os.getcwd()
os.chdir(tmp)


def corre(nombre, *extra):
    main(["IPC_ES_cadena.pre", "WTI_autonomo.pre", "-b", "0", "-estwin", "180",
          "-f", "4", "-a", "agg.txt", "-o", nombre] + list(extra))
    return open(nombre).read()


def variaciones(txt, serie):
    # fuf's table: DATE  VALUE STD  PERIOD STD  ANNUAL STD  ERR; a forecast row
    # is the one whose STD is a number
    bloque = txt.split(f"VARIABLE NAME: {serie}\n")[1].split("FORECAST REPORT: ")[0]
    filas = re.findall(r"^\s*\d+/\d{4}\s+([\d.]+)\s+[\d.]+\s+(-?[\d.]+)\s+[\d.]+",
                       bloque, re.M)[:4]
    return [(float(a), float(b)) for a, b in filas]


def sd_agregado(txt):
    m = re.search(r"Aggregate: SUMA.*?\n\s*1\s+([\d.]+)\s+([\d.]+)", txt, re.S)
    return float(m.group(1)), float(m.group(2))


final = corre("final.out", "-O", "-1")
ventana = corre("ventana.out")
os.chdir(cwd)
shutil.rmtree(tmp, ignore_errors=True)

wf, wv = variaciones(final, "WTI"), variaciones(ventana, "WTI")
print("WTI, origin = end of data :", wf)
print("WTI, origin = window end  :", wv)
niv, sd = sd_agregado(final)
print(f"aggregate from the end of the data, l = 1: level {niv:.4f}, sd {sd:.4f}")

abierto = []
if [v for _, v in wf] == [v for _, v in wv]:
    abierto.append("the path from the end of the data is the window's path")
if abs(wf[0][0] - 60.94) > 0.011 or abs(wf[0][1] - 1.76) > 0.011:
    abierto.append(f"WTI 1/2020 is {wf[0]}, the C gives (60.94, 1.76)")
if abs(sd - 4.7069) > 5e-4:
    abierto.append(f"the aggregate's sd is {sd}, the C gives 4.7069")
if abierto:
    print("ABIERTO:", "; ".join(abierto))
    sys.exit(1)
print("CERRADO")
