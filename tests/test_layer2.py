"""Layer 2: Faust renders against scsynth NRT renders, per SynthDef × signal × control setting.

The metric and tolerance come from the mapping entries the graph uses (loosest wins).
Faust renders are kept in build/renders/ for listening.
"""
import numpy as np
import pytest
import soundfile as sf

from tests import compare, faustrun
from tests import conftest
from tests.conftest import ROOT, defs, translation

JOBS = [(name, job) for name, meta in defs() for job in meta["jobs"]]


@pytest.mark.parametrize("name,job", JOBS, ids=[f"{n}/{j['tag']}" for n, j in JOBS])
def test_fidelity(name, job, record):
    t = translation(name)
    if t is None:
        pytest.skip("translation failed (see layer 1)")
    x, _ = sf.read(ROOT / "signals" / f"{job['signal']}.wav", dtype="float32")
    ref, _ = sf.read(job["nrt"], dtype="float32", always_2d=True)
    # only the controls the program has: a spec'd control the graph never reads is not translated
    setting = {k: v for k, v in job["setting"].items() if k in t.get("controls", {})}
    test = faustrun.render(conftest.BUILD / "faust" / f"{name}.dsp", x, settings=setting)
    out = conftest.BUILD / "renders" / name
    out.mkdir(parents=True, exist_ok=True)
    sf.write(out / f"{job['tag']}.wav", test, faustrun.SR, subtype="FLOAT")

    s = compare.score(t["compare"], ref, test)
    ok = s <= t["tol"]
    record(layer=2, **{"def": name}, tag=job["tag"], metric=t["compare"], score=s, tol=t["tol"],
           result="pass" if ok else "FAIL")
    assert np.isfinite(s) and ok, f"{t['compare']} score {s:.4g} > tol {t['tol']}"


@pytest.mark.parametrize("rate", [44100, 96000])
def test_control_duration_uses_initialized_rate(rate):
    if conftest.PROJECT != ROOT:
        pytest.skip("library regression case")
    # Channel 3 (zero-based) of the existing case_ServerInfo is ControlDur.ir * 750.
    # Other channels have independent server-info mappings, still qualified at 48 kHz.
    dsp = conftest.BUILD / "faust" / "case_ServerInfo.dsp"
    test = faustrun.render_cpp(dsp, np.zeros(2 * faustrun.BLOCK, np.float32), sample_rate=rate)
    expected = np.float32(np.float32(faustrun.BLOCK / rate) * np.float32(750))
    np.testing.assert_array_equal(test[:, 3], np.full(len(test), expected, np.float32))
