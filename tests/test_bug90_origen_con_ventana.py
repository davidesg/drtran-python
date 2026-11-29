"""BUG-90: `-estwin E -O g` forecasts from the origin g with the window's
parameters and scale, as the C does; before, the path left from the window
end and was printed under the origin's dates."""
import os
import subprocess
import sys

import numpy as np
import pytest

drtran = pytest.importorskip("drtran")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "tests", "data", "passthrough")
FILES = [os.path.join(DATA, "IPC_ES_cadena.pre"),
         os.path.join(DATA, "WTI_autonomo.pre")]


def test_the_repro_is_closed():
    r = subprocess.run([sys.executable,
                        os.path.join(ROOT, "scripts", "repro_bug90_origen_con_ventana.py")],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    assert "CERRADO" in r.stdout


def _window_fit(window):
    from drtran import Link, fixed_window_fit, load_pre
    specs = [load_pre(f) for f in FILES]
    links = [Link(0, 1, b=0, r=0, s=0)]
    fit, _cs = fixed_window_fit(specs, links, window)
    return specs, links, fit


def test_forecast_at_uses_the_origins_data_and_the_windows_scale():
    from drtran import build_cast_spec
    from drtran.forecast import forecast, forecast_at
    specs, links, fit = _window_fit(180)
    full = build_cast_spec(specs, links=links)
    en_ventana = forecast(fit, L=4, embed=fit.embed)
    al_final = forecast_at(fit, full, L=4)
    # the scale is the WINDOW's, not the one the 215 observations would give
    assert al_final.sigma2 == pytest.approx(en_ventana.sigma2, rel=1e-12)
    propia = forecast(fit.x, full, L=4, embed=fit.embed)
    assert propia.sigma2 != pytest.approx(en_ventana.sigma2, rel=1e-6)
    # the path leaves from the END of the data, with the window's parameters
    assert np.allclose(al_final.f, propia.f)
    assert not np.allclose(al_final.f, en_ventana.f)
    # and on the fit's own cast nothing changes
    assert np.array_equal(forecast_at(fit, fit.cast_spec, L=4).f, en_ventana.f)
