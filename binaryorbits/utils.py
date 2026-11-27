#!/usr/bin/env python

import gaiamock
import numpy as np

#Dom Rowan 2026

c_funcs = gaiamock.read_in_C_functions()
print(f"gaiamock: {gaiamock.__file__}")

def M2_from_mass_function(fM, M1, sini):

    '''
    Companion mass M2 (Msun) from the spectroscopic mass function
    fM = M2^3 sin^3(i) / (M1+M2)^2, given M1 (Msun) and sin(i). All inputs
    broadcast. The cubic M2^3 sini^3 - fM (M1+M2)^2 = 0 has exactly one
    positive root (the LHS is negative at M2=0 and grows without bound), so
    it is bracketed and found by vectorized bisection, then polished with a
    few Newton steps
    '''

    fM, M1, sini = np.broadcast_arrays(np.asarray(fM, dtype=float),
                                       np.asarray(M1, dtype=float),
                                       np.asarray(sini, dtype=float))
    s3 = sini**3

    def g(M2):
        return M2**3*s3 - fM*(M1+M2)**2

    #Bracket: g(0)<0. If the root M2>=M1 then M2^3 s3 <= 4 fM M2^2, so
    #M2 <= 4 fM/s3; otherwise M2 < M1. Either way M2 < max(M1, 4 fM/s3)
    lo = np.zeros_like(fM)
    hi = 2*np.maximum(M1, 4*fM/s3)

    for _ in range(100):
        mid = 0.5*(lo+hi)
        pos = g(mid) > 0
        hi = np.where(pos, mid, hi)
        lo = np.where(pos, lo, mid)

    M2 = 0.5*(lo+hi)
    for _ in range(3):
        dg = 3*M2**2*s3 - 2*fM*(M1+M2)
        M2 = M2 - g(M2)/dg

    return M2
