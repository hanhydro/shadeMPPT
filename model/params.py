from __future__ import annotations

from functools import lru_cache

import numpy as np

from .bypass import Diode, IdealClamp
from .sdm import Substring
from .string import SeriesString


P0 = dict(V_T=0.025693, N_cells=20, n=1.1, I_sc_ref=10.0, V_oc_ref=13.6, R_s=0.12, R_sh=150.0)


def prelim_substring(G):

    a = P0["n"] * P0["N_cells"] * P0["V_T"]
    I_0 = P0["I_sc_ref"] / np.expm1(P0["V_oc_ref"] / a)
    I_L = P0["I_sc_ref"] * (1.0 + P0["R_s"] / P0["R_sh"]) * G / 1000.0
    return Substring(I_L=I_L, I_0=I_0, R_s=P0["R_s"], R_sh=P0["R_sh"], a=a)


@lru_cache(maxsize=1)
def cec_database():
    import pvlib
    return pvlib.pvsystem.retrieve_sam("CECMod")


def cec_module(name):
    return cec_database()[name]


def cec_substring(name, G, T_c, n_sub=3):

    import pvlib
    m = cec_module(name)
    I_L, I_0, R_s, R_sh, nNsVth = pvlib.pvsystem.calcparams_cec(
        effective_irradiance=G, temp_cell=T_c, alpha_sc=m["alpha_sc"], a_ref=m["a_ref"],
        I_L_ref=m["I_L_ref"], I_o_ref=m["I_o_ref"], R_sh_ref=m["R_sh_ref"], R_s=m["R_s"],
        Adjust=m["Adjust"])
    return Substring(I_L=float(I_L), I_0=float(I_0), R_s=float(R_s) / n_sub,
                     R_sh=float(R_sh) / n_sub, a=float(nNsVth) / n_sub)


def schottky_base(T_c=25.0):

    return Diode.from_datasheet(V_F=0.45, I_F=10.0, n=1.2, R_D=0.005, T_c=T_c)


def bypass_variants(T_c=25.0):

    from .bypass import ActiveBypass
    return {
        "D1_schottky": Diode.from_datasheet(V_F=0.45, I_F=10.0, n=1.2, R_D=0.005, T_c=T_c),
        "D2_low_drop_schottky": Diode.from_datasheet(V_F=0.35, I_F=10.0, n=1.05, R_D=0.003, T_c=T_c),
        "D3_pn_junction": Diode.from_datasheet(V_F=0.70, I_F=10.0, n=1.5, R_D=0.010, T_c=T_c, phi_B=1.12, xti=3.0),
        "A1_active_switch": ActiveBypass(R_on=0.0026),
    }


def _diode_fit(V_F25, V_F125, I_F, n, R_D, xti=2.0):

    from scipy.optimize import brentq
    f = lambda phi: float(Diode.from_datasheet(V_F25, I_F, n, R_D, phi_B=phi, xti=xti).at_temperature(125.0)
                          .forward_voltage(I_F)) - V_F125
    phi = brentq(f, 0.2, 2.0)
    return Diode.from_datasheet(V_F25, I_F, n, R_D, phi_B=phi, xti=xti)


def bypass_evidence():

    from .bypass import ActiveBypass
    return {
        "E1_schottky_VSB2045": _diode_fit(0.46, 0.35, 10.0, n=1.1, R_D=0.004),
        "E2_trench_SBR10U45": _diode_fit(0.42, 0.38, 10.0, n=1.1, R_D=0.005),
        "E3_smart_SM74611": ActiveBypass(R_on=0.003, tc_per_K=0.01),
        "E4_pn_sensitivity": _diode_fit(0.87, 0.67, 10.0, n=1.5, R_D=0.010, xti=3.0),
    }


def two_substring(sub1, sub2, bypass):

    return SeriesString(subs=(sub1, sub2), bypass=(bypass, bypass))
