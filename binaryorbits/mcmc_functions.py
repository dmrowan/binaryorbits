#!/usr/bin/env python

import numba
import numpy as np

#Dom Rowan 2026

desc="""
Functions for fitting Gaia epoch astrometry and RVs with EMCEE

The astrometric model is the 12-parameter Thiele-Innes solution used by
gaiamock, theta = (ra_off, dec_off, plx, pmra, pmdec, lnP, ecc, phi_p,
A, B, F, G). The epoch astrometry is predicted by
get_residual_array_12par_solution, a numba port of the function of the same
name in gaiamock's compiled C library (tests/test_residual_port.py checks
that the two agree to rounding).

The RV model is the standard Keplerian, theta = (K1, gamma, phi_p, x, y,
lnP, *rv_offsets), with x = sqrt(ecc)*cos(omega) and y = sqrt(ecc)*sin(omega).
gamma is the systemic velocity of the reference instrument (offset_group 0)
and rv_offsets are the offsets of each other offset_group relative to it, so
theta is unchanged when there is only one instrument. The
eccentric anomaly solve is numba-jitted since there is no C backend for it.
phi_p is named to match gaiamock's own phi_p kwarg (get_astrometric_chi2),
not the more common RV convention of phi0 -- it's the same phase quantity

The joint ast+RV model reuses the 12-parameter ast theta plus (K1, gamma,
omega, *rv_offsets): lnP, ecc, and phi_p are shared with the astrometric solution
rather than fit twice. omega is its own free parameter
because astrometry alone can't tell omega from omega+pi (Omega and omega
both shift by pi and produce the same A, B, F, G) -- RV breaks that
degeneracy, so the prior only ties omega to the TI-implied value mod pi

The double-lined (SB2) models add K2 right after K1: theta = (K1, K2,
gamma, phi_p, x, y, lnP, *rv_offsets) for RVs alone, and the 12-parameter
ast theta + (K1, K2, gamma, omega, *rv_offsets) for the joint fit. Star 2
shares the orbit, gamma, and instrument offsets and moves with -K2

With fit_jitter=True, ln(jitter) in km/s is appended to the end of theta:
one term for the SB1 models, two (star 1, star 2) for the SB2 models. The
jitter s is added to the RV errors in quadrature, with the ln(variance)
normalization term kept. Its prior is p(s) ~ 1/sqrt(s^2 + sigma0^2),
uniform below sigma0 (the median RV error) and log-uniform above it, capped
at jitter_max. In ln(s) that is p ~ s/sqrt(s^2 + sigma0^2) after the
Jacobian, so no lower bound is needed

Every model samples lnP = ln(period/day) with a flat prior between
ln(period_min) and ln(period_max), i.e. a log-uniform prior on the period.
period_min and period_max are still given in days. The likelihoods
exponentiate lnP before calling the model functions (rv_model and
get_residual_array_12par_solution), which take the period in days
"""

#gaiamock's C code defines PI as this truncated value (#define PI
#3.14159265358979), not M_PI -- the astrometric model has to use the same
#constant to reproduce it exactly
GAIAMOCK_PI = 3.14159265358979

def package_ast_data(t_ast_yr, psi, plx_factor, ast_obs, ast_err):

    '''
    Cast the epoch astrometry to contiguous doubles once, returning the
    tuple (t_ast_yr, psi, plx_factor, ast_obs, ast_err) that the astrometric
    likelihoods take as ast_data
    '''

    return tuple(np.ascontiguousarray(a, dtype=np.double)
                 for a in (t_ast_yr, psi, plx_factor, ast_obs, ast_err))

@numba.jit(nopython=True, cache=True)
def lnlike_ast(theta, ast_data, reject_outlier=False):

    t_ast_yr, psi, plx_factor, ast_obs, ast_err = ast_data

    #theta[5] is lnP; the port of gaiamock's C takes the period in days
    theta_ti = theta[:12].copy()
    theta_ti[5] = np.exp(theta[5])

    resids = get_residual_array_12par_solution(t_ast_yr, psi, plx_factor,
                                               ast_obs, ast_err, theta_ti)

    #drop-one objective, matching gaiamock's reject_outlier convention
    if reject_outlier:
        resids[np.argmax(np.abs(resids))] = 0

    return -0.5*np.dot(resids, resids)

@numba.jit(nopython=True, cache=True)
def lnprior_ast(theta, period_min=10, period_max=1e4,
                parallax_mu=None, parallax_sigma=None):

    #short-circuit scalar checks; nans fail the comparisons and return -inf
    plx = theta[2]
    lnP = theta[5]
    ecc = theta[6]
    phi_p = theta[7]

    if not (plx > 0):
        return -np.inf
    if not (np.log(period_min) <= lnP <= np.log(period_max)):
        return -np.inf
    if not (0 <= ecc < 1):
        return -np.inf
    if not (0 <= phi_p <= 2*np.pi):
        return -np.inf

    if parallax_mu is not None:
        return -0.5*((plx-parallax_mu)/parallax_sigma)**2
    return 0.0

@numba.jit(nopython=True, cache=True)
def lnprob_ast(theta, ast_data,
               period_min=10, period_max=1e4,
               parallax_mu=None, parallax_sigma=None,
               reject_outlier=False):

    lp = lnprior_ast(theta, period_min=period_min, period_max=period_max,
                     parallax_mu=parallax_mu, parallax_sigma=parallax_sigma)

    if np.isinf(lp):
        return -np.inf

    like = lnlike_ast(theta, ast_data, reject_outlier=reject_outlier)
    if not np.isfinite(like):
        return -np.inf

    return lp+like

@numba.jit(nopython=True, cache=True)
def _kepler_start3(ecc, M):

    #closed-form cubic-order starting guess, ported from gaiamock's C
    #KeplerStart3 (http://alpheratz.net/dynamics/twobody/KeplerIterations_summary.pdf)
    ecc2 = ecc*ecc
    ecc3 = ecc*ecc2
    cosM = np.cos(M)

    return M + (-0.5*ecc3 + ecc + (ecc2 + 1.5*cosM*ecc3)*cosM)*np.sin(M)

@numba.jit(nopython=True, cache=True)
def _eps3_correction(ecc, M, x):

    #cubic-order (Halley-type) correction, ported from gaiamock's C eps3
    cosx = np.cos(x)
    sinx = np.sin(x)

    t2 = -1 + ecc*cosx
    t4 = ecc*sinx
    t5 = -x + t4 + M
    t6 = t5/(0.5*t5*t4/t2 + t2)

    return t5/((0.5*sinx - (1.0/6.0)*cosx*t6)*ecc*t6 + t2)

@numba.jit(nopython=True, cache=True)
def eccentric_anomaly_kepler_start(M, e):

    '''
    Solve Kepler's equation the way gaiamock's C solve_Kepler_equation does:
    a closed-form cubic-order starting guess (_kepler_start3) instead of
    E0=M, then a cubic-order correction each iteration (_eps3_correction)
    instead of first-order Newton. Used for both the astrometric and the RV
    orbits, so joint fits solve Kepler's equation the same way on both sides

    Takes ~3 iterations at any e <= 0.999, and costs about the same per call
    as plain Newton from E0=M for e <= 0.9 while staying fast and convergent
    as e->1, where Newton slows down and starts diverging near periastron
    (e >~ 0.99). It does fail for a small fraction of solves near
    periastron at e=0.9999 (hits max_iterations); gaiamock's C has the same
    failure there

    The mean anomaly is wrapped with fmod and gaiamock's truncated PI, and
    the loop stops at |dE| <= tolerance, exactly as in the C, so this agrees
    with gaiamock's solve_Kepler_equation to rounding (~1e-15; the last bit
    can differ where the C build fuses multiply-adds)
    '''

    max_iterations = 100
    tolerance = 1e-10

    M_norm = np.fmod(M, 2*GAIAMOCK_PI)
    if M_norm < 0:
        M_norm += 2*GAIAMOCK_PI

    E = _kepler_start3(e, M_norm)

    for _ in range(max_iterations):
        E_prev = E
        E = E_prev - _eps3_correction(e, M_norm, E_prev)

        if np.abs(E - E_prev) <= tolerance:
            return E

    return E

@numba.jit(nopython=True, cache=True)
def get_residual_array_12par_solution(t_ast_yr, psi, plx_factor, ast_obs,
                                      ast_err, theta):

    '''
    numba port of gaiamock's C get_residual_array_12par_solution
    (kepler_solve_astrometry.c, gaiamock v1.0.0). theta is the 12-parameter
    Thiele-Innes solution (ra_off, dec_off, plx, pmra, pmdec, period, ecc,
    phi_p, A, B, F, G); returns the uncertainty-scaled residuals
    (ast_pred - ast_obs)/ast_err. Arithmetic is written in the same order as
    the C so the two agree to rounding
    '''

    ra_off, dec_off, plx, pmra, pmdec, period, ecc, phi_p = theta[:8]
    A, B, F, G = theta[8], theta[9], theta[10], theta[11]

    sqrt_1me2 = np.sqrt(1 - ecc*ecc)

    resids = np.empty(len(t_ast_yr))
    for j in range(len(t_ast_yr)):
        M = 2*GAIAMOCK_PI*t_ast_yr[j]*365.25/period - phi_p
        E = eccentric_anomaly_kepler_start(M, ecc)

        X = np.cos(E) - ecc
        Y = sqrt_1me2*np.sin(E)

        Lambda_pred = ((ra_off + pmra*t_ast_yr[j] + B*X + G*Y)*np.sin(psi[j]) +
                       (dec_off + pmdec*t_ast_yr[j] + A*X + F*Y)*np.cos(psi[j]) +
                       plx_factor[j]*plx)
        resids[j] = (Lambda_pred - ast_obs[j])/ast_err[j]

    return resids

@numba.jit(nopython=True, cache=True)
def rv_model(t, K1, gamma, phi_p, x, y, period):

    #x = sqrt(e) cos omega
    #y = sqrt(e) sin omega
    ecc = x**2 + y**2
    omega = np.arctan2(y, x)

    cosw = np.cos(omega)
    sinw = np.sin(omega)

    M = ((2*np.pi*t)/period) - phi_p
    E = np.zeros(len(M))
    for i in range(len(M)):
        E[i] = eccentric_anomaly_kepler_start(M[i], ecc)

    cosf = (np.cos(E) - ecc) / (1 - ecc*np.cos(E))
    sinf = (np.sqrt(1-ecc**2) * np.sin(E)) / (1 - ecc*np.cos(E))

    return gamma + K1*(cosw*cosf - sinw*sinf + ecc*cosw)

@numba.jit(nopython=True, cache=True)
def lnlike_sb1(theta, t, rv, rv_err, offset_group, fit_jitter=False):

    K1, gamma, phi_p, x, y, lnP = theta[:6]
    rv_offsets = theta[6:-1] if fit_jitter else theta[6:]

    model = rv_model(t, K1, gamma, phi_p, x, y, np.exp(lnP))
    if np.any(np.isnan(model)):
        return -np.inf

    #Each RV is shifted by its instrument's offset from the reference
    #instrument, which has offset_group 0 and no offset
    model = model + np.concatenate((np.zeros(1), rv_offsets))[offset_group]

    if fit_jitter:
        var = rv_err**2 + np.exp(2*theta[-1])
        return -0.5*np.sum((rv-model)**2/var + np.log(var))

    return -0.5*np.sum(((rv-model)/rv_err)**2)

@numba.jit(nopython=True, cache=True)
def lnprior_sb1(theta, period_min=10, period_max=1e4, ecc_max=0.9,
               rv_offset_sigma=1.5, fit_jitter=False, jitter_sigma0=np.nan,
               jitter_max=5.0):

    #jitter_sigma0 defaults to nan rather than None so numba can type the
    #jitter branch even when fit_jitter is off; with fit_jitter on and no
    #jitter_sigma0 given, the prior is nan and emcee stops with an error
    K1 = theta[0]
    phi_p = theta[2]
    x = theta[3]
    y = theta[4]
    lnP = theta[5]

    if not (K1 > 0):
        return -np.inf
    if not (0 <= x**2+y**2 < ecc_max):
        return -np.inf
    if not (np.log(period_min) <= lnP <= np.log(period_max)):
        return -np.inf
    if not (0 <= phi_p <= 2*np.pi):
        return -np.inf

    #Offsets get a Gaussian prior of width rv_offset_sigma (km/s) centered
    #on zero, with a hard bound at 10 km/s -- an offset near the bound
    #shows up in the posterior and means something else is wrong
    rv_offsets = theta[6:-1] if fit_jitter else theta[6:]

    lp = 0.0
    for rv_offset in rv_offsets:
        if not (np.abs(rv_offset) <= 10):
            return -np.inf
        if rv_offset_sigma is not None:
            lp += -0.5*(rv_offset/rv_offset_sigma)**2

    #ln(jitter) is the last entry of theta, jitter_sigma0 its prior knee
    if fit_jitter:
        ln_s = theta[-1]
        if not (ln_s < np.log(jitter_max)):
            return -np.inf
        lp += ln_s - 0.5*np.log(np.exp(2*ln_s) + jitter_sigma0**2)

    return lp

@numba.jit(nopython=True, cache=True)
def lnprob_sb1(theta, t, rv, rv_err, offset_group, period_min=10, period_max=1e4,
              ecc_max=0.9, rv_offset_sigma=1.5, fit_jitter=False,
              jitter_sigma0=np.nan, jitter_max=5.0):

    lp = lnprior_sb1(theta, period_min=period_min, period_max=period_max,
                    ecc_max=ecc_max, rv_offset_sigma=rv_offset_sigma,
                    fit_jitter=fit_jitter, jitter_sigma0=jitter_sigma0,
                    jitter_max=jitter_max)
    if np.isinf(lp):
        return -np.inf

    like = lnlike_sb1(theta, t, rv, rv_err, offset_group, fit_jitter=fit_jitter)
    if not np.isfinite(like):
        return -np.inf

    return lp+like

@numba.jit(nopython=True, cache=True)
def _omega_from_thiele_innes(A, B, F, G):

    #argument of periapsis implied by the TI elements, following the same
    #w = (wp+wm)/2 construction as gaiamock.get_Campbell_elements, wrapped
    #to [0, 2*pi). That function always reports Omega in [0, pi) by adding
    #pi to both w and Omega when Omega<0 -- an arbitrary convention, since
    #(Omega, w) and (Omega+pi, w+pi) give identical A, B, F, G. lnprior_ast_sb1
    #accounts for this by tying the RV omega to this value mod pi, not mod 2pi
    wp_minus_Omega = np.arctan2(B - F, A + G)
    wm_minus_Omega = np.arctan2(-B - F, A - G)

    w = (wp_minus_Omega + wm_minus_Omega) / 2.0
    Omega = (wp_minus_Omega - wm_minus_Omega) / 2.0

    if Omega < 0:
        w += np.pi

    return w % (2*np.pi)

@numba.jit(nopython=True, cache=True)
def _wrapped_angle_diff(a, b, period):

    #smallest signed difference between two angles, wrapped to (-period/2, period/2]
    d = (a - b) % period
    if d > period/2:
        d -= period
    return d

@numba.jit(nopython=True, cache=True)
def lnlike_ast_sb1(theta, ast_data, rv_data, reject_outlier=False,
                   fit_jitter=False):

    like_ast = lnlike_ast(theta[:12], ast_data, reject_outlier=reject_outlier)
    if not np.isfinite(like_ast):
        return -np.inf

    lnP, ecc, phi_p = theta[5], theta[6], theta[7]
    K1, gamma, omega = theta[12], theta[13], theta[14]

    x = np.sqrt(ecc)*np.cos(omega)
    y = np.sqrt(ecc)*np.sin(omega)

    t_rv, rv, rv_err, offset_group = rv_data
    theta_rv = np.concatenate((np.array([K1, gamma, phi_p, x, y, lnP]),
                               theta[15:]))
    like_rv = lnlike_sb1(theta_rv, t_rv, rv, rv_err, offset_group,
                         fit_jitter=fit_jitter)
    if not np.isfinite(like_rv):
        return -np.inf

    return like_ast + like_rv

@numba.jit(nopython=True, cache=True)
def lnprior_ast_sb1(theta, period_min=10, period_max=1e4,
                   parallax_mu=None, parallax_sigma=None,
                   omega_tol=0.2, rv_offset_sigma=1.5, fit_jitter=False,
                   jitter_sigma0=np.nan, jitter_max=5.0):

    '''
    omega_tol is a hard bound, in radians, on how far the free RV omega
    (theta[14]) is allowed to stray from the omega implied by the TI
    elements (theta[8:12]), mod pi -- see _omega_from_thiele_innes

    rv_offset_sigma sets the prior on the RV offsets
    (theta[15:]), as in lnprior_sb1
    '''

    lp = lnprior_ast(theta[:12], period_min=period_min, period_max=period_max,
                     parallax_mu=parallax_mu, parallax_sigma=parallax_sigma)
    if np.isinf(lp):
        return -np.inf

    K1 = theta[12]
    omega = theta[14]

    if not (K1 > 0):
        return -np.inf

    A, B, F, G = theta[8], theta[9], theta[10], theta[11]
    omega_ast = _omega_from_thiele_innes(A, B, F, G)

    if np.abs(_wrapped_angle_diff(omega, omega_ast, np.pi)) > omega_tol:
        return -np.inf

    rv_offsets = theta[15:-1] if fit_jitter else theta[15:]

    for rv_offset in rv_offsets:
        if not (np.abs(rv_offset) <= 10):
            return -np.inf
        if rv_offset_sigma is not None:
            lp += -0.5*(rv_offset/rv_offset_sigma)**2

    #ln(jitter) is the last entry of theta, as in lnprior_sb1
    if fit_jitter:
        ln_s = theta[-1]
        if not (ln_s < np.log(jitter_max)):
            return -np.inf
        lp += ln_s - 0.5*np.log(np.exp(2*ln_s) + jitter_sigma0**2)

    return lp

@numba.jit(nopython=True, cache=True)
def lnprob_ast_sb1(theta, ast_data, rv_data,
                  period_min=10, period_max=1e4,
                  parallax_mu=None, parallax_sigma=None,
                  omega_tol=0.2, reject_outlier=False,
                  rv_offset_sigma=1.5, fit_jitter=False, jitter_sigma0=np.nan,
                  jitter_max=5.0):

    lp = lnprior_ast_sb1(theta, period_min=period_min, period_max=period_max,
                        parallax_mu=parallax_mu, parallax_sigma=parallax_sigma,
                        omega_tol=omega_tol, rv_offset_sigma=rv_offset_sigma,
                        fit_jitter=fit_jitter, jitter_sigma0=jitter_sigma0,
                        jitter_max=jitter_max)
    if np.isinf(lp):
        return -np.inf

    like = lnlike_ast_sb1(theta, ast_data, rv_data,
                         reject_outlier=reject_outlier, fit_jitter=fit_jitter)
    if not np.isfinite(like):
        return -np.inf

    return lp+like

@numba.jit(nopython=True, cache=True)
def lnlike_sb2(theta, t, rv1, rv1_err, rv2, rv2_err, offset_group, mask1, mask2,
               fit_jitter=False):

    '''
    Double-lined RV likelihood, theta = (K1, K2, gamma, phi_p, x, y, lnP,
    *rv_offsets). Both stars share the orbit shape, gamma, and the per-
    instrument offsets; star 2 moves with -K2. The Keplerian shape is solved
    once and scaled by K1 and -K2, so this costs about the same as lnlike_sb1

    mask1/mask2 pick the epochs with a measured RV1/RV2 -- an epoch where
    the lines are blended can have one component missing (NaN), and it just
    drops out of that star's term

    With fit_jitter, theta ends with ln(jitter) for star 1, then star 2
    '''

    K1, K2, gamma, phi_p, x, y, lnP = theta[:7]
    rv_offsets = theta[7:-2] if fit_jitter else theta[7:]

    #unit-amplitude, zero-gamma Keplerian curve shared by both stars
    shape = rv_model(t, 1.0, 0.0, phi_p, x, y, np.exp(lnP))
    if np.any(np.isnan(shape)):
        return -np.inf

    base = gamma + np.concatenate((np.zeros(1), rv_offsets))[offset_group]

    if fit_jitter:
        r1 = (rv1 - (base + K1*shape))[mask1]
        r2 = (rv2 - (base - K2*shape))[mask2]
        var1 = rv1_err[mask1]**2 + np.exp(2*theta[-2])
        var2 = rv2_err[mask2]**2 + np.exp(2*theta[-1])
        return -0.5*(np.sum(r1**2/var1 + np.log(var1)) +
                     np.sum(r2**2/var2 + np.log(var2)))

    r1 = ((rv1 - (base + K1*shape))/rv1_err)[mask1]
    r2 = ((rv2 - (base - K2*shape))/rv2_err)[mask2]

    return -0.5*(np.dot(r1, r1) + np.dot(r2, r2))

@numba.jit(nopython=True, cache=True)
def lnprior_sb2(theta, period_min=10, period_max=1e4, ecc_max=0.9,
                rv_offset_sigma=1.5, fit_jitter=False, jitter_sigma0=(np.nan, np.nan),
                jitter_max=5.0):

    '''
    Same priors as lnprior_sb1, plus K2 > 0. With fit_jitter, theta ends
    with ln(jitter) for star 1 then star 2, and jitter_sigma0 is the pair
    (sigma0_1, sigma0_2) of prior knees
    '''

    K1 = theta[0]
    K2 = theta[1]
    phi_p = theta[3]
    x = theta[4]
    y = theta[5]
    lnP = theta[6]

    if not (K1 > 0):
        return -np.inf
    if not (K2 > 0):
        return -np.inf
    if not (0 <= x**2+y**2 < ecc_max):
        return -np.inf
    if not (np.log(period_min) <= lnP <= np.log(period_max)):
        return -np.inf
    if not (0 <= phi_p <= 2*np.pi):
        return -np.inf

    rv_offsets = theta[7:-2] if fit_jitter else theta[7:]

    lp = 0.0
    for rv_offset in rv_offsets:
        if not (np.abs(rv_offset) <= 10):
            return -np.inf
        if rv_offset_sigma is not None:
            lp += -0.5*(rv_offset/rv_offset_sigma)**2

    if fit_jitter:
        for ln_s, sigma0 in zip(theta[-2:], jitter_sigma0):
            if not (ln_s < np.log(jitter_max)):
                return -np.inf
            lp += ln_s - 0.5*np.log(np.exp(2*ln_s) + sigma0**2)

    return lp

@numba.jit(nopython=True, cache=True)
def lnprob_sb2(theta, t, rv1, rv1_err, rv2, rv2_err, offset_group, mask1, mask2,
               period_min=10, period_max=1e4, ecc_max=0.9, rv_offset_sigma=1.5,
               fit_jitter=False, jitter_sigma0=(np.nan, np.nan), jitter_max=5.0):

    lp = lnprior_sb2(theta, period_min=period_min, period_max=period_max,
                     ecc_max=ecc_max, rv_offset_sigma=rv_offset_sigma,
                     fit_jitter=fit_jitter, jitter_sigma0=jitter_sigma0,
                     jitter_max=jitter_max)
    if np.isinf(lp):
        return -np.inf

    like = lnlike_sb2(theta, t, rv1, rv1_err, rv2, rv2_err, offset_group,
                      mask1, mask2, fit_jitter=fit_jitter)
    if not np.isfinite(like):
        return -np.inf

    return lp+like

@numba.jit(nopython=True, cache=True)
def lnlike_ast_sb2(theta, ast_data, sb2_data, reject_outlier=False,
                   fit_jitter=False):

    '''
    theta = 12-parameter ast theta + (K1, K2, gamma, omega, *rv_offsets),
    with lnP, ecc, and phi_p shared, as in lnlike_ast_sb1
    '''

    like_ast = lnlike_ast(theta[:12], ast_data, reject_outlier=reject_outlier)
    if not np.isfinite(like_ast):
        return -np.inf

    lnP, ecc, phi_p = theta[5], theta[6], theta[7]
    K1, K2, gamma, omega = theta[12], theta[13], theta[14], theta[15]

    x = np.sqrt(ecc)*np.cos(omega)
    y = np.sqrt(ecc)*np.sin(omega)

    theta_sb2 = np.concatenate((np.array([K1, K2, gamma, phi_p, x, y, lnP]),
                                theta[16:]))
    t, rv1, rv1_err, rv2, rv2_err, offset_group, mask1, mask2 = sb2_data
    like_rv = lnlike_sb2(theta_sb2, t, rv1, rv1_err, rv2, rv2_err, offset_group,
                         mask1, mask2, fit_jitter=fit_jitter)
    if not np.isfinite(like_rv):
        return -np.inf

    return like_ast + like_rv

@numba.jit(nopython=True, cache=True)
def lnprior_ast_sb2(theta, period_min=10, period_max=1e4,
                    parallax_mu=None, parallax_sigma=None,
                    omega_tol=0.2, rv_offset_sigma=1.5, fit_jitter=False,
                    jitter_sigma0=(np.nan, np.nan), jitter_max=5.0):

    '''
    Same priors as lnprior_ast_sb1 (including the omega mod pi tie to the
    TI elements), plus K2 > 0. With fit_jitter, theta ends with ln(jitter)
    for star 1 then star 2, and jitter_sigma0 is the pair (sigma0_1, sigma0_2)
    '''

    lp = lnprior_ast(theta[:12], period_min=period_min, period_max=period_max,
                     parallax_mu=parallax_mu, parallax_sigma=parallax_sigma)
    if np.isinf(lp):
        return -np.inf

    K1 = theta[12]
    K2 = theta[13]
    omega = theta[15]

    if not (K1 > 0):
        return -np.inf
    if not (K2 > 0):
        return -np.inf

    A, B, F, G = theta[8], theta[9], theta[10], theta[11]
    omega_ast = _omega_from_thiele_innes(A, B, F, G)

    if np.abs(_wrapped_angle_diff(omega, omega_ast, np.pi)) > omega_tol:
        return -np.inf

    rv_offsets = theta[16:-2] if fit_jitter else theta[16:]

    for rv_offset in rv_offsets:
        if not (np.abs(rv_offset) <= 10):
            return -np.inf
        if rv_offset_sigma is not None:
            lp += -0.5*(rv_offset/rv_offset_sigma)**2

    if fit_jitter:
        for ln_s, sigma0 in zip(theta[-2:], jitter_sigma0):
            if not (ln_s < np.log(jitter_max)):
                return -np.inf
            lp += ln_s - 0.5*np.log(np.exp(2*ln_s) + sigma0**2)

    return lp

@numba.jit(nopython=True, cache=True)
def lnprob_ast_sb2(theta, ast_data, sb2_data,
                   period_min=10, period_max=1e4,
                   parallax_mu=None, parallax_sigma=None,
                   omega_tol=0.2, reject_outlier=False,
                   rv_offset_sigma=1.5, fit_jitter=False, jitter_sigma0=(np.nan, np.nan),
                   jitter_max=5.0):

    lp = lnprior_ast_sb2(theta, period_min=period_min, period_max=period_max,
                         parallax_mu=parallax_mu, parallax_sigma=parallax_sigma,
                         omega_tol=omega_tol, rv_offset_sigma=rv_offset_sigma,
                         fit_jitter=fit_jitter, jitter_sigma0=jitter_sigma0,
                         jitter_max=jitter_max)
    if np.isinf(lp):
        return -np.inf

    like = lnlike_ast_sb2(theta, ast_data, sb2_data,
                          reject_outlier=reject_outlier, fit_jitter=fit_jitter)
    if not np.isfinite(like):
        return -np.inf

    return lp+like
