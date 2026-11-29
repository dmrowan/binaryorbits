#!/usr/bin/env python

'''
Check that mcmc_functions.get_residual_array_12par_solution (numba) matches
gaiamock's C get_residual_array_12par_solution to machine precision.

Run with pytest, or directly: python tests/test_residual_port.py
'''

import ctypes
import os

import numpy as np

from binaryorbits import gaia_data, mcmc_functions
from binaryorbits.utils import c_funcs

XML = os.path.join(os.path.dirname(__file__), '..', 'notebooks',
                   'GAIA_DR4_PRERELEASE_EPOCH_ASTROMETRY_RAW.xml')

#allowed disagreement, in units of the float64 spacing (ulp) of the terms
#summed into each residual. A residual is a small difference of large terms
#(positions of up to ~1e4 mas over errors of ~0.1 mas), so measuring against
#the residual itself would count ordinary cancellation as disagreement. The
#C build lets the compiler fuse multiply-adds, so the last bit or two can
#differ even with identical arithmetic, and Kepler's equation amplifies an
#ulp in M by 1/(1 - e cos E) near periastron at high eccentricity
MAX_ULP = 64


def c_residuals(t_ast_yr, psi, plx_factor, ast_obs, ast_err, theta):

    arrs = [np.ascontiguousarray(a, dtype=np.double)
            for a in (t_ast_yr, psi, plx_factor, ast_obs, ast_err, theta)]
    out = np.empty(len(arrs[0]), dtype=np.double)
    c_funcs.get_residual_array_12par_solution(
        ctypes.c_int(len(out)), *[ctypes.c_void_p(a.ctypes.data) for a in arrs],
        ctypes.c_void_p(out.ctypes.data))
    return out


def random_thetas(rng, n):

    #broad coverage: periods from days to 300 yr, ecc up to 0.999, phases
    #over [0, 2pi] and slightly beyond, TI constants from ~0.01 to ~100 mas
    theta = np.empty((n, 12))
    theta[:, 0:2] = rng.normal(0, 5, (n, 2))                   # ra_off, dec_off
    theta[:, 2] = 10**rng.uniform(-1, 2, n)                    # plx
    theta[:, 3:5] = rng.normal(0, 50, (n, 2))                  # pmra, pmdec
    theta[:, 5] = 10**rng.uniform(0, 5, n)                     # period [d]
    theta[:, 6] = np.concatenate([[0.0, 0.9, 0.99, 0.999],
                                  rng.uniform(0, 0.999, n-4)])  # ecc
    theta[:, 7] = rng.uniform(-0.5, 2*np.pi+0.5, n)            # phi_p
    theta[:, 8:12] = rng.normal(0, 1, (n, 4))*10**rng.uniform(-2, 2, (n, 1))
    return theta


def datasets(rng):

    #real DR4 epoch astrometry from the notebooks
    if os.path.exists(XML):
        for source_id, df in gaia_data.by_source(XML).items():
            arrays = gaia_data.to_gaiamock_arrays(df)[:5]
            yield f'DR4 {source_id}', arrays

    #synthetic: many epochs, including negative times
    n = 500
    yield 'synthetic', (np.sort(rng.uniform(-3, 3, n)),
                        rng.uniform(0, 2*np.pi, n),
                        rng.uniform(-1, 1, n),
                        rng.normal(0, 3, n),
                        rng.uniform(0.05, 1, n))


def term_scale(t_ast_yr, plx_factor, ast_obs, ast_err, theta, resid):

    #sum of the magnitudes of everything added into each residual, in units
    #of ast_err. |X|, |Y| <= 2, so the orbit terms are bounded by 2*|A..G|
    ra_off, dec_off, plx, pmra, pmdec = theta[:5]
    pred = resid*ast_err + ast_obs
    return (np.abs(ra_off) + np.abs(dec_off) +
            (np.abs(pmra) + np.abs(pmdec))*np.abs(t_ast_yr) +
            2*np.abs(theta[8:12]).sum() + np.abs(plx_factor*plx) +
            np.abs(pred) + np.abs(ast_obs))/ast_err


def compare(n_theta=2000, seed=42, verbose=False):

    rng = np.random.default_rng(seed)
    worst = 0.0
    for name, arrays in datasets(rng):
        arrays = [np.ascontiguousarray(a, dtype=np.double) for a in arrays]
        t_ast_yr, psi, plx_factor, ast_obs, ast_err = arrays
        max_ulp = 0.0
        max_abs = 0.0
        n_exact = 0
        n_total = 0
        for theta in random_thetas(rng, n_theta):
            ref = c_residuals(*arrays, theta)
            got = mcmc_functions.get_residual_array_12par_solution(*arrays, theta)

            diff = np.abs(got - ref)
            scale = term_scale(t_ast_yr, plx_factor, ast_obs, ast_err, theta, ref)
            max_abs = max(max_abs, diff.max())
            max_ulp = max(max_ulp, (diff/np.spacing(scale)).max())
            n_exact += np.sum(diff == 0)
            n_total += len(diff)

            #the chi2 the sampler uses, through lnlike_ast's dot product
            assert np.isclose(np.dot(got, got), np.dot(ref, ref),
                              rtol=1e-13, atol=0)
        if verbose:
            print(f'{name:28s} n_obs={len(arrays[0]):4d}  '
                  f'bit-identical={n_exact/n_total:6.1%}  '
                  f'max |diff|={max_abs:.1e}  max ulp={max_ulp:.1f}')
        worst = max(worst, max_ulp)
    return worst


def test_residual_port_matches_c():
    assert compare() <= MAX_ULP


def test_lnlike_ast_samples_lnP():

    #the sampler's theta carries lnP in slot 5; lnlike_ast must exponentiate
    #it before the model, matching the C chi2 evaluated with period in days
    rng = np.random.default_rng(1)
    _, arrays = next(datasets(rng))
    ast_data = mcmc_functions.package_ast_data(*arrays)
    for theta in random_thetas(rng, 200):
        theta_ln = theta.copy()
        theta_ln[5] = np.log(theta[5])
        ref = c_residuals(*ast_data, theta)
        assert np.isclose(mcmc_functions.lnlike_ast(theta_ln, ast_data),
                          -0.5*np.dot(ref, ref), rtol=1e-12, atol=0)


if __name__ == '__main__':
    worst = compare(verbose=True)
    print(f'worst case: {worst:.1f} ulp (limit {MAX_ULP})')
    print('PASS' if worst <= MAX_ULP else 'FAIL')
