from __future__ import annotations

from dataclasses import replace

import numpy as np

from .bypass import Diode
from .params import cec_substring
from .string import SeriesString


def bypass_at(b, dT):

    if isinstance(b, Diode):
        return b.at_temperature(b.T_c + dT)
    return replace(b, R_on=b.R_on * (1 + b.tc_per_K * dT))


def string_current(name, G1, G2, T, V, b, dT1=0.0, dG1=0.0, dTD=0.0):


    bb = bypass_at(b, dTD)
    st = SeriesString(subs=(cec_substring(name, G1 + dG1, T + dT1), cec_substring(name, G2, T + dT1)), bypass=(bb, bb))
    return st.current(np.asarray(V, dtype=float))
