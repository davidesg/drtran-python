"""BUG-92: mtram announces drtran's version. BUG-93: write_inp creates its
folder. On the package that is imported (the wheel too); the repro,
scripts/repro_bug92_93_uso.py, checks the same on src/."""
import asyncio
import os
import warnings

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data", "p07")
ES = os.path.join(D, "es_cpi_m10_clase.pre")
WTI = os.path.join(D, "wti_ar1_clase.pre")


def test_bug92_initialize_announces_drtrans_version():
    pytest.importorskip("mcp")
    import drtran
    import drtran.mcp_server as M
    from mcp.shared.memory import create_connected_server_and_client_session

    async def run():
        async with create_connected_server_and_client_session(M.mcp._mcp_server) as s:
            return await s.initialize()

    assert asyncio.run(run()).serverInfo.version == drtran.__version__


def test_bug93_write_inp_creates_its_folder(tmp_path):
    pytest.importorskip("mcp")
    if not os.path.exists(ES):
        pytest.skip("tests/data/p07 not in this tree")
    warnings.filterwarnings("ignore")
    import drtran.mcp_server as M

    M.load_pre("B93", f"{ES},{WTI}", check=False)
    M.set_network("B93", '[{"out":0,"inp":1,"b":0,"r":0,"s":0}]')
    M.estimate("B93")
    dest = tmp_path / "no" / "existe"
    M.write_inp("B93", outdir=str(dest))
    assert (dest / "B93.out").exists()
