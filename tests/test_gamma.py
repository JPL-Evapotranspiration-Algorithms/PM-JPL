import numpy as np
import pytest

from PMJPL.model import PMJPL


def LE(Ps_Pa=77500.0, **kwargs):
    results = PMJPL(
        NDVI=np.array([0.45]),
        Rn_Wm2=np.array([500.0]),
        G_Wm2=np.array([60.0]),
        Ta_C=np.array([20.0]),
        Tmin_C=np.array([12.0]),
        RH=np.array([0.4]),
        IGBP=np.array([10]),
        elevation_m=np.array([2240.0]),
        Ps_Pa=np.array([Ps_Pa]),
        offline_mode=True,
        **kwargs,
    )
    return float(results["LE_Wm2"][0])


def test_gamma_argument_is_used():
    assert LE(gamma_Jkg=np.array([30.0])) > LE(gamma_Jkg=np.array([66.2])) + 1.0


def test_gamma_follows_pressure_by_default():
    # 51.4 Pa/K at 77,500 Pa and 20 C, below the constant 66.2
    assert LE() == pytest.approx(LE(gamma_Jkg=np.array([51.4])), rel=0.01)
    assert LE() > LE(gamma_Jkg=np.array([66.2])) + 1.0
