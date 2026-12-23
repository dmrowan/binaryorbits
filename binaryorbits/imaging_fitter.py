#!/usr/bin/env python

import numba
import numpy as np

from .mcmc_functions import (eccentric_anomaly_kepler_start,
                             get_residual_array_12par_solution,
                             lnlike_sb1)

#Dom Rowan 2026

desc="""
Joint fit of a single-lined binary with a resolved companion: RVs, Gaia DR4
epoch astrometry, and one or more projected angular separations from
imaging (no position angle). The Hipparcos-Gaia proper motions from the
HGCA (Brandt 2021) can be added as a fourth term

theta = (K1, gamma, phi_p, x, y, lnP, a_mas, cosi, dist, Omega, flux_ratio,
         ln_sigma_ast, *rv_offsets, [ln_jitter])

    K1, gamma      [km/s]  RV semi-amplitude of the star with RVs (the
                           primary) and systemic velocity of the reference
                           instrument
    phi_p          [rad]   mean anomaly = 2 pi t/P - phi_p, with t measured
                           from the DR4 reference epoch (J2017.5)
    x, y                   sqrt(ecc)*cos(omega), sqrt(ecc)*sin(omega), omega
                           the argument of periastron of the primary (the RV
                           omega)
    lnP                    ln(period/day)
    a_mas          [mas]   semi-major axis of the relative orbit
    cosi                   cosine of the inclination, on (-1, 1): the sky
                           orbit has a sense of rotation
    dist           [pc]    distance; the parallax is 1000/dist
    Omega          [rad]   longitude of the ascending node, bounded to
                           [Omega_min, Omega_min + 2 pi) by the prior (not
                           wrapped); Omega_min is 0 by default
    flux_ratio             companion / primary flux in the Gaia G band
    ln_sigma_ast           ln of the astrometric jitter [mas], added in
                           quadrature to the along-scan errors
    rv_offsets, ln_jitter  as in mcmc_functions.lnlike_sb1

The first six entries, the offsets, and the jitter are the theta of
mcmc_functions.lnlike_sb1, which is called for the RV term

Times: the RV times and the separation epochs are in days from the DR4
reference epoch (JD 2457936.875), and the Gaia times in years from it, so
one phi_p serves all three

Separation: a_mas * r(t) * sqrt(1 - sin^2(i) sin^2(f + omega)). It only sees
cos^2(i) and does not depend on Omega

Gaia: the photocentre orbit is the primary's orbit scaled, with semi-major
axis a0 = a_mas*(frac - beta), frac = M2/(M1+M2) (mass_fraction) and
beta = flux_ratio/(1+flux_ratio). The Thiele-Innes constants are built
from (a0, omega, Omega, i) with gaiamock's formulas, using the RV omega of
the primary. Omega is defined by that choice: with omega fixed by the RVs
the astrometry determines Omega over the full [0, 2 pi), but it can differ
by pi from an Omega quoted for the relative orbit. The prior requires
a0 > 0, i.e. the photocentre is on the primary's side of the barycentre

The position offsets and proper motion (ra_off, dec_off, pmra, pmdec) enter
the along-scan model linearly, so with flat priors they are integrated out
analytically at each step instead of sampled. linear_solution returns their
best-fit values for a given theta

HGCA (optional), following orvara's mode without the Hipparcos intermediate
data (Brandt et al. 2021): the Hipparcos proper motion and the
Hipparcos-Gaia positional-difference proper motion are each a 2-vector with
its covariance, modelled as the barycentric proper motion (the same one
integrated out above) plus the photocentre orbit's contribution. That
contribution is a finite difference over the Hipparcos mission and a
difference of 3-point Simpson averages of the position over each mission,
which assumes the period is long compared with the missions. The HGCA Gaia
proper motion is not used: the DR4 epoch astrometry already holds that
information
"""

N_ORBIT = 12   #entries of theta before the RV offsets

#1 AU/day in km/s
AU_PER_DAY_KMS = 1731.45683681

#The DR4 reference epoch as a Julian year; HGCA epochs are Julian years
DR4_REF_JYEAR = 2017.5

#orvara's mission baselines in years: Hipparcos (Data.dt_H) and Gaia EDR3
HIP_MISSION_YR = 3.36
EDR3_BASELINE_YR = 2.76

@numba.jit(nopython=True, cache=True)
def projected_sep_model(t, a_mas, phi_p, x, y, period, cosi):

    '''
    Projected angular separation [mas] of the relative orbit at times t
    [days from the DR4 reference epoch]. period in days
    '''

    ecc = x**2 + y**2
    omega = np.arctan2(y, x)

    model = np.empty(len(t))
    for i in range(len(t)):
        E = eccentric_anomaly_kepler_start(2*np.pi*t[i]/period - phi_p, ecc)

        cosf = (np.cos(E) - ecc) / (1 - ecc*np.cos(E))
        sinf = (np.sqrt(1-ecc**2) * np.sin(E)) / (1 - ecc*np.cos(E))
        sinfw = sinf*np.cos(omega) + cosf*np.sin(omega)

        r = (1 - ecc**2) / (1 + ecc*cosf)
        model[i] = a_mas * r * np.sqrt(1 - (1-cosi**2)*sinfw**2)

    return model

@numba.jit(nopython=True, cache=True)
def mass_fraction(K1, period, ecc, a_mas, cosi, dist):

    '''
    M2/(M1+M2) = a1/a: K1 [km/s], period [day] and ecc give a1*sin(i), and
    a_mas [mas] with dist [pc] gives the relative semi-major axis in AU
    '''

    a_au = a_mas*dist/1000
    a1sini = K1*period*np.sqrt(1-ecc**2) / (2*np.pi*AU_PER_DAY_KMS)

    return a1sini / (a_au*np.sqrt(1-cosi**2))

def hgca_data(row, dt_hip=HIP_MISSION_YR, dt_gaia=EDR3_BASELINE_YR):

    '''
    The hgca tuple for lnlike from one HGCA row (astropy Table row or dict),
    in mas/yr: (epochs, dt, pm_obs, Cinv, lndet2piC)

        epochs = [ra_hip, dec_hip, ra_gaia, dec_gaia], years from J2017.5
        dt = [dt_hip, dt_gaia], the mission baselines in years
        pm_obs = [[pmra_hip, pmdec_hip], [pmra_hg, pmdec_hg]]
        Cinv = the inverse 2x2 covariance of each
        lndet2piC = ln det(2 pi C) of each
    '''

    epochs = np.array([row['epoch_ra_hip'], row['epoch_dec_hip'],
                       row['epoch_ra_gaia'], row['epoch_dec_gaia']], dtype=np.double) - DR4_REF_JYEAR
    dt = np.array([dt_hip, dt_gaia], dtype=np.double)
    pm_obs = np.array([[row['pmra_hip'], row['pmdec_hip']],
                       [row['pmra_hg'], row['pmdec_hg']]], dtype=np.double)

    Cinv = np.empty((2, 2, 2))
    lndet2piC = np.empty(2)
    for k, key in enumerate(['hip', 'hg']):
        era = float(row[f'pmra_{key}_error'])
        edec = float(row[f'pmdec_{key}_error'])
        rho = float(row[f'pmra_pmdec_{key}'])
        C = np.array([[era**2, rho*era*edec], [rho*era*edec, edec**2]])
        Cinv[k] = np.linalg.inv(C)
        lndet2piC[k] = np.linalg.slogdet(2*np.pi*C)[1]

    return epochs, dt, pm_obs, Cinv, lndet2piC

@numba.jit(nopython=True, cache=True)
def _ast_system(theta, ast_data, hgca):

    '''
    The pieces of the Gaussian integral over the linear terms
    p = (ra_off, dec_off, pmra, pmdec): returns (M, b, chi2, norm) with

        M = X^T W X + sum_k P^T C_k^-1 P
        b = X^T W r + sum_k P^T C_k^-1 r_k
        chi2 = r^T W r + sum_k r_k^T C_k^-1 r_k
        norm = sum ln(2 pi / w) + sum_k ln det(2 pi C_k)

    r is the along-scan data minus the parallax and orbit model, X the
    design matrix of the linear terms, W the weights with the astrometric
    jitter. The sums over k are the two HGCA proper motions, r_k the
    observed minus the orbit's proper motion and P the matrix that picks
    (pmra, pmdec) out of p; they are left out when hgca is None
    '''

    t_ast_yr, psi, plx_factor, ast_obs, ast_err = ast_data

    K1 = theta[0]
    phi_p = theta[2]
    ecc = theta[3]**2 + theta[4]**2
    omega = np.arctan2(theta[4], theta[3])
    period = np.exp(theta[5])
    a_mas, cosi, dist, Omega, flux_ratio = theta[6], theta[7], theta[8], theta[9], theta[10]

    #Photocentre orbit and its Thiele-Innes constants (gaiamock convention)
    frac = mass_fraction(K1, period, ecc, a_mas, cosi, dist)
    a0 = a_mas*(frac - flux_ratio/(1 + flux_ratio))

    cw, sw = np.cos(omega), np.sin(omega)
    cO, sO = np.cos(Omega), np.sin(Omega)
    A = a0*(cw*cO - sw*sO*cosi)
    B = a0*(cw*sO + sw*cO*cosi)
    F = -a0*(sw*cO + cw*sO*cosi)
    G = -a0*(sw*sO - cw*cO*cosi)

    #Parallax + orbit, with the linear terms set to zero
    theta12 = np.array([0.0, 0.0, 1000/dist, 0.0, 0.0, period, ecc, phi_p, A, B, F, G])
    n = len(ast_obs)
    r = ast_obs - get_residual_array_12par_solution(t_ast_yr, psi, plx_factor,
                                                    np.zeros(n), np.ones(n), theta12)

    w = 1/(ast_err**2 + np.exp(2*theta[11]))

    X = np.empty((n, 4))
    X[:, 0] = np.sin(psi)
    X[:, 1] = np.cos(psi)
    X[:, 2] = t_ast_yr*np.sin(psi)
    X[:, 3] = t_ast_yr*np.cos(psi)

    M = X.T @ (X*w.reshape(-1, 1))
    b = X.T @ (r*w)
    chi2 = np.sum(w*r**2)
    norm = np.sum(np.log(2*np.pi/w))

    if hgca is not None:
        epochs, dt, pm_obs, Cinv, lndet2piC = hgca
        t_ra_h, t_dec_h, t_ra_g, t_dec_g = epochs[0], epochs[1], epochs[2], epochs[3]
        h_h, h_g = dt[0]/2, dt[1]/2

        #Photocentre position (Delta alpha*, Delta delta) at 3 points around
        #each epoch; RA and Dec have their own epochs, as in orvara
        t = np.array([t_ra_h - h_h, t_ra_h, t_ra_h + h_h,
                      t_dec_h - h_h, t_dec_h, t_dec_h + h_h,
                      t_ra_g - h_g, t_ra_g, t_ra_g + h_g,
                      t_dec_g - h_g, t_dec_g, t_dec_g + h_g])
        xo = np.empty(12)
        yo = np.empty(12)
        for j in range(12):
            E = eccentric_anomaly_kepler_start(2*np.pi*t[j]*365.25/period - phi_p, ecc)
            Xe = np.cos(E) - ecc
            Ye = np.sqrt(1 - ecc*ecc)*np.sin(E)
            xo[j] = B*Xe + G*Ye
            yo[j] = A*Xe + F*Ye

        #Hipparcos: finite difference over the mission. Hipparcos-Gaia:
        #difference of the Simpson-averaged positions
        pm_orb = np.empty((2, 2))
        pm_orb[0, 0] = (xo[2] - xo[0])/dt[0]
        pm_orb[0, 1] = (yo[5] - yo[3])/dt[0]
        pm_orb[1, 0] = ( (xo[6] + 4*xo[7] + xo[8])/6 -
                         (xo[0] + 4*xo[1] + xo[2])/6 ) / (t_ra_g - t_ra_h)
        pm_orb[1, 1] = ( (yo[9] + 4*yo[10] + yo[11])/6 -
                         (yo[3] + 4*yo[4] + yo[5])/6 ) / (t_dec_g - t_dec_h)

        for k in range(2):
            rk = pm_obs[k] - pm_orb[k]
            M[2:, 2:] += Cinv[k]
            b[2:] += Cinv[k] @ rk
            chi2 += rk @ (Cinv[k] @ rk)
        norm += np.sum(lndet2piC)

    return M, b, chi2, norm

@numba.jit(nopython=True, cache=True)
def linear_solution(theta, ast_data, hgca=None):

    '''Best-fit (ra_off, dec_off, pmra, pmdec) [mas, mas/yr] for theta'''

    M, b, chi2, norm = _ast_system(theta, ast_data, hgca)
    return np.linalg.solve(M, b)

@numba.jit(nopython=True, cache=True)
def lnlike(theta, rv_data, sep_data, ast_data, hgca=None, fit_jitter=False):

    '''
    RV + separation + Gaia epoch astrometry, plus the two HGCA proper
    motions when hgca (from hgca_data) is given

    rv_data = (t, rv, rv_err, offset_group), sep_data = (t, sep, sep_err),
    ast_data = mcmc_functions.package_ast_data(...)

    The astrometric part is integrated over the linear terms with flat
    priors (see _ast_system):
    ln L = -1/2 (chi2 - b^T M^-1 b + norm + ln det M) + 2 ln(2 pi)
    '''

    t_rv, rv, rv_err, offset_group = rv_data
    t_sep, sep, sep_err = sep_data

    theta_rv = np.concatenate((theta[:6], theta[N_ORBIT:]))
    like_rv = lnlike_sb1(theta_rv, t_rv, rv, rv_err, offset_group, fit_jitter=fit_jitter)
    if not np.isfinite(like_rv):
        return -np.inf

    model_sep = projected_sep_model(t_sep, theta[6], theta[2], theta[3], theta[4],
                                    np.exp(theta[5]), theta[7])
    like_sep = -0.5*np.sum(((sep - model_sep)/sep_err)**2)

    M, b, chi2, norm = _ast_system(theta, ast_data, hgca)
    chi2 -= b @ np.linalg.solve(M, b)
    sign, logdet = np.linalg.slogdet(M)
    like_ast = -0.5*(chi2 + norm + logdet) + 2*np.log(2*np.pi)

    return like_rv + like_sep + like_ast

@numba.jit(nopython=True, cache=True)
def lnprior(theta, period_min=10, period_max=1e4, ecc_max=0.9, dist_max=1000.,
            distance_mu=np.nan, distance_sigma=np.nan,
            flux_ratio_mu=np.nan, flux_ratio_sigma=np.nan,
            ln_sigma_ast_min=-10., ln_sigma_ast_max=1., Omega_min=0.,
            rv_offset_sigma=1.5, fit_jitter=False, jitter_sigma0=np.nan,
            jitter_max=5.0):

    '''
    Flat in lnP, cosi, Omega, dist (0 to dist_max), ln_sigma_ast, and
    flux_ratio (>= 0). Omega is bounded to [Omega_min, Omega_min + 2 pi);
    move Omega_min (e.g. to -pi) for a system whose Omega is near 0. distance_mu/distance_sigma [pc] and
    flux_ratio_mu/flux_ratio_sigma add Gaussians; nan (the default) leaves
    them out

    Hard constraints: K1 > 0, ecc < ecc_max, a_mas > 0, and
    beta < frac < 1 with frac = M2/(M1+M2) and
    beta = flux_ratio/(1+flux_ratio), i.e. M1 > 0 and a photocentre orbit
    on the primary's side of the barycentre

    The RV offsets and RV jitter have the priors of mcmc_functions.lnprior_sb1
    '''

    K1 = theta[0]
    ecc = theta[3]**2 + theta[4]**2
    lnP = theta[5]
    a_mas, cosi, dist, Omega, flux_ratio, ln_sigma_ast = theta[6:N_ORBIT]

    if not (K1 > 0):
        return -np.inf
    if not (0 <= ecc < ecc_max):
        return -np.inf
    if not (np.log(period_min) <= lnP <= np.log(period_max)):
        return -np.inf
    if not (a_mas > 0):
        return -np.inf
    if not (-1 < cosi < 1):
        return -np.inf
    if not (0 < dist < dist_max):
        return -np.inf
    if not (Omega_min <= Omega < Omega_min + 2*np.pi):
        return -np.inf
    if not (flux_ratio >= 0):
        return -np.inf
    if not (ln_sigma_ast_min < ln_sigma_ast < ln_sigma_ast_max):
        return -np.inf

    frac = mass_fraction(K1, np.exp(lnP), ecc, a_mas, cosi, dist)
    if not (flux_ratio/(1 + flux_ratio) < frac < 1):
        return -np.inf

    lp = 0.0
    if not np.isnan(distance_mu):
        lp += -0.5*((dist - distance_mu)/distance_sigma)**2
    if not np.isnan(flux_ratio_mu):
        lp += -0.5*((flux_ratio - flux_ratio_mu)/flux_ratio_sigma)**2

    rv_offsets = theta[N_ORBIT:-1] if fit_jitter else theta[N_ORBIT:]
    for rv_offset in rv_offsets:
        if not (np.abs(rv_offset) <= 10):
            return -np.inf
        if rv_offset_sigma is not None:
            lp += -0.5*(rv_offset/rv_offset_sigma)**2

    #ln(jitter) is the last entry of theta, as in mcmc_functions.lnprior_sb1
    if fit_jitter:
        ln_s = theta[-1]
        if not (ln_s < np.log(jitter_max)):
            return -np.inf
        lp += ln_s - 0.5*np.log(np.exp(2*ln_s) + jitter_sigma0**2)

    return lp

@numba.jit(nopython=True, cache=True)
def lnprob(theta, rv_data, sep_data, ast_data, hgca=None,
           period_min=10, period_max=1e4, ecc_max=0.9, dist_max=1000.,
           distance_mu=np.nan, distance_sigma=np.nan,
           flux_ratio_mu=np.nan, flux_ratio_sigma=np.nan,
           ln_sigma_ast_min=-10., ln_sigma_ast_max=1., Omega_min=0.,
           rv_offset_sigma=1.5, fit_jitter=False, jitter_sigma0=np.nan,
           jitter_max=5.0):

    #Omega is bounded to one 2 pi window by the prior rather than wrapped here: with
    #wrapping every 2 pi branch is equally good, the walkers spread over many
    #branches, and ensemble moves built from differences between walkers
    #stop being accepted. A posterior that straddles the edge of the window
    #shows up as two pieces at its ends; move Omega_min to avoid that

    lp = lnprior(theta, period_min=period_min, period_max=period_max,
                 ecc_max=ecc_max, dist_max=dist_max,
                 distance_mu=distance_mu, distance_sigma=distance_sigma,
                 flux_ratio_mu=flux_ratio_mu, flux_ratio_sigma=flux_ratio_sigma,
                 ln_sigma_ast_min=ln_sigma_ast_min, ln_sigma_ast_max=ln_sigma_ast_max,
                 Omega_min=Omega_min, rv_offset_sigma=rv_offset_sigma, fit_jitter=fit_jitter,
                 jitter_sigma0=jitter_sigma0, jitter_max=jitter_max)
    if not np.isfinite(lp):
        return -np.inf

    like = lnlike(theta, rv_data, sep_data, ast_data, hgca, fit_jitter=fit_jitter)
    if not np.isfinite(like):
        return -np.inf

    return lp+like
