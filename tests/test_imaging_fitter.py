#!/usr/bin/env python

'''
Checks of imaging_fitter on synthetic data:

1. the analytic integral over the linear astrometric terms (ra_off, dec_off,
   pmra, pmdec) matches a Monte Carlo integral, with and without the HGCA
   proper motions
2. for data simulated from known parameters, the posterior is higher at
   those parameters than at parameters shifted one at a time

Run with pytest, or directly: python tests/test_imaging_fitter.py
'''

import numpy as np
from scipy.stats import multivariate_normal

from binaryorbits import imaging_fitter, mcmc_functions

#K1, gamma, phi_p, x, y, lnP, a_mas, cosi, dist, Omega, flux_ratio, ln_sigma_ast, rv_offset
ECC, OMEGA = 0.4, 1.1
TRUTH = np.array([6.0, 12.0, 2.0, np.sqrt(ECC)*np.cos(OMEGA), np.sqrt(ECC)*np.sin(OMEGA),
                  np.log(6000.0), 60.0, 0.45, 150.0, 4.0, 0.02, np.log(0.05), 0.3])
LINEAR = np.array([0.4, -0.2, 15.0, -8.0])   #ra_off, dec_off, pmra, pmdec


def photocentre_theta12(theta, linear):

    '''gaiamock's 12-parameter vector for theta, written out independently of _ast_system'''

    K1, gamma, phi_p, x, y, lnP, a_mas, cosi, dist, Omega, flux_ratio = theta[:11]
    ecc, omega, period = x**2 + y**2, np.arctan2(y, x), np.exp(lnP)
    frac = imaging_fitter.mass_fraction(K1, period, ecc, a_mas, cosi, dist)
    a0 = a_mas*(frac - flux_ratio/(1 + flux_ratio))
    A = a0*(np.cos(omega)*np.cos(Omega) - np.sin(omega)*np.sin(Omega)*cosi)
    B = a0*(np.cos(omega)*np.sin(Omega) + np.sin(omega)*np.cos(Omega)*cosi)
    F = -a0*(np.sin(omega)*np.cos(Omega) + np.cos(omega)*np.sin(Omega)*cosi)
    G = -a0*(np.sin(omega)*np.sin(Omega) - np.cos(omega)*np.cos(Omega)*cosi)
    return np.array([linear[0], linear[1], 1000/dist, linear[2], linear[3],
                     period, ecc, phi_p, A, B, F, G])


def orbit_xy(theta12, t_yr):

    '''Photocentre (Delta alpha*, Delta delta) [mas] of the orbit alone at t_yr'''

    period, ecc, phi_p, A, B, F, G = theta12[5:]
    E = np.array([mcmc_functions.eccentric_anomaly_kepler_start(
            2*np.pi*t*365.25/period - phi_p, ecc) for t in t_yr])
    X, Y = np.cos(E) - ecc, np.sqrt(1 - ecc**2)*np.sin(E)
    return B*X + G*Y, A*X + F*Y


def simulate(seed=1, noise=True):

    rng = np.random.default_rng(seed)
    period = np.exp(TRUTH[5])

    #RVs from two instruments over ~1.5 orbits, the second offset by TRUTH[12]
    t_rv = np.sort(rng.uniform(-9000, 1500, 80))
    offset_group = (rng.uniform(size=80) < 0.4).astype(np.int64)
    rv_err = np.full(80, 0.15)
    rv = ( mcmc_functions.rv_model(t_rv, TRUTH[0], TRUTH[1], TRUTH[2], TRUTH[3], TRUTH[4], period) +
           np.array([0.0, TRUTH[12]])[offset_group] )

    #Two separation epochs
    t_sep = np.array([2500.0, 3300.0])
    sep_err = np.array([0.5, 0.5])
    sep = imaging_fitter.projected_sep_model(t_sep, TRUTH[6], TRUTH[2], TRUTH[3], TRUTH[4],
                                             period, TRUTH[7])

    #Gaia-like scans over 5.5 yr
    n = 60
    t_ast_yr = np.sort(rng.uniform(-3.0, 2.5, n))
    psi = rng.uniform(0, 2*np.pi, n)
    plx_factor = 0.7*np.sin(2*np.pi*t_ast_yr + psi)
    ast_err = np.full(n, 0.08)
    theta12 = photocentre_theta12(TRUTH, LINEAR)
    ast_obs = mcmc_functions.get_residual_array_12par_solution(
            t_ast_yr, psi, plx_factor, np.zeros(n), np.ones(n), theta12)

    #HGCA-like row: the barycentric proper motion plus the orbit's
    #contribution, computed as orvara does
    row = {'epoch_ra_hip': 1991.1, 'epoch_dec_hip': 1991.3,
           'epoch_ra_gaia': 2015.9, 'epoch_dec_gaia': 2016.1,
           'pmra_hip_error': 0.6, 'pmdec_hip_error': 0.5, 'pmra_pmdec_hip': 0.1,
           'pmra_hg_error': 0.03, 'pmdec_hg_error': 0.025, 'pmra_pmdec_hg': -0.2}
    ep = np.array([row['epoch_ra_hip'], row['epoch_dec_hip'],
                   row['epoch_ra_gaia'], row['epoch_dec_gaia']]) - 2017.5
    hh, hg = imaging_fitter.HIP_MISSION_YR/2, imaging_fitter.EDR3_BASELINE_YR/2
    simpson = np.array([1, 4, 1])/6
    x_rh, _ = orbit_xy(theta12, ep[0] + np.array([-hh, 0, hh]))
    _, y_dh = orbit_xy(theta12, ep[1] + np.array([-hh, 0, hh]))
    x_rg, _ = orbit_xy(theta12, ep[2] + np.array([-hg, 0, hg]))
    _, y_dg = orbit_xy(theta12, ep[3] + np.array([-hg, 0, hg]))
    row['pmra_hip'] = LINEAR[2] + (x_rh[2] - x_rh[0])/(2*hh)
    row['pmdec_hip'] = LINEAR[3] + (y_dh[2] - y_dh[0])/(2*hh)
    row['pmra_hg'] = LINEAR[2] + (simpson @ x_rg - simpson @ x_rh)/(ep[2] - ep[0])
    row['pmdec_hg'] = LINEAR[3] + (simpson @ y_dg - simpson @ y_dh)/(ep[3] - ep[1])

    if noise:
        rv = rv + rv_err*rng.standard_normal(80)
        sep = sep + sep_err*rng.standard_normal(2)
        ast_obs = ast_obs + np.hypot(ast_err, np.exp(TRUTH[11]))*rng.standard_normal(n)

    rv_data = (t_rv, rv, rv_err, offset_group)
    sep_data = (t_sep, sep, sep_err)
    ast_data = mcmc_functions.package_ast_data(t_ast_yr, psi, plx_factor, ast_obs, ast_err)

    return rv_data, sep_data, ast_data, imaging_fitter.hgca_data(row)


def test_linear_marginalisation():

    rv_data, sep_data, ast_data, hgca = simulate()
    t_ast_yr, psi, plx_factor, ast_obs, ast_err = ast_data
    var = ast_err**2 + np.exp(2*TRUTH[11])

    #only the astrometric part of lnlike depends on the linear terms, so
    #compare lnlike minus its RV and separation parts
    theta_rv = np.concatenate((TRUTH[:6], TRUTH[12:]))
    like_rv = mcmc_functions.lnlike_sb1(theta_rv, *rv_data)
    model_sep = imaging_fitter.projected_sep_model(sep_data[0], TRUTH[6], TRUTH[2], TRUTH[3],
                                                   TRUTH[4], np.exp(TRUTH[5]), TRUTH[7])
    like_sep = -0.5*np.sum(((sep_data[1] - model_sep)/sep_data[2])**2)

    for use_hgca in (None, hgca):

        def full_lnlike(linear):
            r = mcmc_functions.get_residual_array_12par_solution(
                    t_ast_yr, psi, plx_factor, ast_obs, np.sqrt(var),
                    photocentre_theta12(TRUTH, linear))
            lnl = -0.5*np.sum(r**2 + np.log(2*np.pi*var))
            if use_hgca is not None:
                epochs, dt, pm_obs, Cinv, lndet2piC = use_hgca
                theta12 = photocentre_theta12(TRUTH, linear)
                hh, hg = dt/2
                s = np.array([1, 4, 1])/6
                x_rh, _ = orbit_xy(theta12, epochs[0] + np.array([-hh, 0, hh]))
                _, y_dh = orbit_xy(theta12, epochs[1] + np.array([-hh, 0, hh]))
                x_rg, _ = orbit_xy(theta12, epochs[2] + np.array([-hg, 0, hg]))
                _, y_dg = orbit_xy(theta12, epochs[3] + np.array([-hg, 0, hg]))
                pm_orb = np.array([[(x_rh[2] - x_rh[0])/dt[0], (y_dh[2] - y_dh[0])/dt[0]],
                                   [(s @ x_rg - s @ x_rh)/(epochs[2] - epochs[0]),
                                    (s @ y_dg - s @ y_dh)/(epochs[3] - epochs[1])]])
                for k in range(2):
                    d = linear[2:] + pm_orb[k] - pm_obs[k]
                    lnl += -0.5*(d @ Cinv[k] @ d + lndet2piC[k])
            return lnl

        best = imaging_fitter.linear_solution(TRUTH, ast_data, use_hgca)
        X = np.vstack([np.sin(psi), np.cos(psi), t_ast_yr*np.sin(psi), t_ast_yr*np.cos(psi)]).T
        fisher = X.T @ (X/var[:, None])
        if use_hgca is not None:
            fisher[2:, 2:] += use_hgca[3][0] + use_hgca[3][1]
        proposal = multivariate_normal(best, 4*np.linalg.inv(fisher))
        draws = proposal.rvs(20000, random_state=1)
        log_w = np.array([full_lnlike(d) for d in draws]) - proposal.logpdf(draws)
        mc = np.log(np.mean(np.exp(log_w - log_w.max()))) + log_w.max()

        analytic = imaging_fitter.lnlike(TRUTH, rv_data, sep_data, ast_data, use_hgca) - like_rv - like_sep
        print(f"hgca={'yes' if use_hgca is not None else 'no'}: analytic {analytic:.4f}, Monte Carlo {mc:.4f}")
        assert abs(analytic - mc) < 0.05

        #the best-fit linear terms recover the simulated ones within the noise
        assert np.all(np.abs(best - LINEAR) < [0.2, 0.2, 0.2, 0.2])


def test_posterior_peaks_at_truth():

    #noiseless data, so the likelihood maximum is at the simulated
    #parameters exactly, apart from the jitter term
    rv_data, sep_data, ast_data, hgca = simulate(noise=False)
    kwargs = dict(period_max=2e4)

    shifts = np.array([0.2, 0.2, 0.1, 0.03, 0.03, 0.02, 3.0, 0.05, 5.0, 0.1, 0.015, 0.0, 0.2])

    for use_hgca in (None, hgca):
        lp0 = imaging_fitter.lnprob(TRUTH, rv_data, sep_data, ast_data, use_hgca, **kwargs)
        assert np.isfinite(lp0)
        for i in range(len(TRUTH)):
            if shifts[i] == 0:
                continue
            for sign in (1, -1):
                theta = TRUTH.copy()
                theta[i] += sign*shifts[i]
                lp = imaging_fitter.lnprob(theta, rv_data, sep_data, ast_data, use_hgca, **kwargs)
                assert lp < lp0, f'parameter {i} shifted by {sign*shifts[i]}: {lp} >= {lp0}'

    #Omega + pi is a different (worse) orbit, and Omega is bounded to [0, 2 pi)
    theta = TRUTH.copy()
    theta[9] += 2*np.pi
    assert not np.isfinite(imaging_fitter.lnprob(theta, rv_data, sep_data, ast_data, hgca, **kwargs))
    theta[9] = (TRUTH[9] + np.pi) % (2*np.pi)
    assert imaging_fitter.lnprob(theta, rv_data, sep_data, ast_data, hgca, **kwargs) < lp0 - 10


if __name__ == '__main__':
    test_linear_marginalisation()
    test_posterior_peaks_at_truth()
    print('all passed')
