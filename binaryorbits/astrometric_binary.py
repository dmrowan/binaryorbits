#!/usr/bin/env python

from astropy.coordinates import get_body_barycentric
from astropy.time import Time
from astropy import units as u
import corner
import emcee
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import rc
rc('text', usetex=True)
import numpy as np
import pandas as pd
import pickle

from . import gaia_data
from . import mcmc_functions
from . import plotutils
from . import utils
from .utils import gaiamock, c_funcs

#Dom Rowan 2026

DR4_REF_JD = 2457936.875   # gaiamock.rescale_times_astrometry, data_release='dr4'
AU_PER_DAY_KMS = (1*u.AU/u.day).to('km/s').value   # 1731.46 km/s

mcmc_cols = ['ra_off', 'dec_off', 'plx', 'pmra', 'pmdec',
             'period', 'ecc', 'phi_p', 'A', 'B', 'F', 'G']

mcmc_cols_rv = ['K1', 'gamma', 'phi_p', 'x', 'y', 'period']

mcmc_cols_ast_rv = mcmc_cols + ['K1', 'gamma', 'omega']

#Axis labels and unit strings for every chain column, shared by the corner
#plot methods. Columns missing here fall back to the raw column name
CORNER_LABELS = {
        'ra_off': r'$\Delta\alpha^*\ \rm{[mas]}$',
        'dec_off': r'$\Delta\delta\ \rm{[mas]}$',
        'plx': r'$\varpi\ \rm{[mas]}$',
        'pmra': r'$\mu_{\alpha^*}\ \rm{[mas/yr]}$',
        'pmdec': r'$\mu_{\delta}\ \rm{[mas/yr]}$',
        'period': r'$P\ \rm{[d]}$',
        'ecc': 'Ecc',
        'phi_p': r'$\phi_p\ \rm{[rad]}$',
        'phi_p_deg': r'$\phi_p\ \rm{[deg]}$',
        'Tp': r'$T_p\ \rm{[d]}$',
        'T0': r'$T_0\ \rm{[d]}$',
        'a0': r'$a_0\ \rm{[mas]}$',
        'Omega': r'$\Omega\ \rm{[rad]}$',
        'Omega_deg': r'$\Omega\ \rm{[deg]}$',
        'omega': r'$\omega\ \rm{[rad]}$',
        'omega_deg': r'$\omega\ \rm{[deg]}$',
        'omega_ast': r'$\omega_{ast}\ \rm{[rad]}$',
        'omega_ast_deg': r'$\omega_{ast}\ \rm{[deg]}$',
        'incl': r'$i\ \rm{[rad]}$',
        'incl_deg': r'$i\ \rm{[deg]}$',
        'fM': r'$f(M)\ \rm{[M_\odot]}$',
        'K1_pred': r'$K_{1,\rm{pred}}\ \rm{[km/s]}$',
        'M1': r'$M_1\ \rm{[M_\odot]}$',
        'M2': r'$M_2\ \rm{[M_\odot]}$',
        'q': r'$q=M_2/M_1$',
        'eps': r'$\epsilon=F_2/F_1$',
        'fM_rv': r'$f(M)_{RV}\ \rm{[M_\odot]}$',
        'A': r'$A\ \rm{[mas]}$',
        'B': r'$B\ \rm{[mas]}$',
        'F': r'$F\ \rm{[mas]}$',
        'G': r'$G\ \rm{[mas]}$',
        'K1': r'$K_1\ \rm{[km/s]}$',
        'gamma': r'$\gamma\ \rm{[km/s]}$',
        'a1_m_a0': r'$a_1-a_0\ \rm{[AU]}$'}

CORNER_UNITS = {
        'ra_off': r'$\rm{[mas]}$',
        'dec_off': r'$\rm{[mas]}$',
        'plx': r'$\rm{[mas]}$',
        'pmra': r'$\rm{[mas/yr]}$',
        'pmdec': r'$\rm{[mas/yr]}$',
        'period': r'$[\rm{d}]$',
        'ecc': '',
        'phi_p': r'$[\rm{rad}]$',
        'phi_p_deg': r'$[\rm{deg}]$',
        'Tp': r'$[\rm{d}]$',
        'T0': r'$[\rm{d}]$',
        'a0': r'$\rm{[mas]}$',
        'Omega': r'$[\rm{rad}]$',
        'Omega_deg': r'$[\rm{deg}]$',
        'omega': r'$[\rm{rad}]$',
        'omega_deg': r'$[\rm{deg}]$',
        'omega_ast': r'$[\rm{rad}]$',
        'omega_ast_deg': r'$[\rm{deg}]$',
        'incl': r'$[\rm{rad}]$',
        'incl_deg': r'$[\rm{deg}]$',
        'fM': r'$\rm{[M_\odot]}$',
        'K1_pred': r'$\rm{[km/s]}$',
        'M1': r'$\rm{[M_\odot]}$',
        'M2': r'$\rm{[M_\odot]}$',
        'q': '',
        'eps': '',
        'fM_rv': r'$\rm{[M_\odot]}$',
        'A': r'$\rm{[mas]}$',
        'B': r'$\rm{[mas]}$',
        'F': r'$\rm{[mas]}$',
        'G': r'$\rm{[mas]}$',
        'K1': r'$\rm{[km/s]}$',
        'gamma': r'$\rm{[km/s]}$',
        'a1_m_a0': r'$\rm{[AU]}$'}

#Per-sampler label overrides: the joint chain carries both fM/fM_rv and
#omega/omega_ast, so its generic labels are qualified to tell them apart
CORNER_LABEL_OVERRIDES = {
        'ast_rv_sampler': {
                'fM': r'$f(M)_{ast}\ \rm{[M_\odot]}$',
                'omega': r'$\omega_{RV}\ \rm{[rad]}$',
                'omega_deg': r'$\omega_{RV}\ \rm{[deg]}$'}}

#Default columns for plot_corner, per sampler
DEFAULT_CORNER_PARAMS = {
        'ast_sampler': ['plx', 'pmra', 'pmdec', 'period', 'ecc', 'Tp',
                        'a0', 'Omega', 'omega', 'incl'],
        'rv_sampler': ['K1', 'gamma', 'T0', 'ecc', 'omega', 'period'],
        'ast_rv_sampler': ['plx', 'period', 'ecc', 'Tp', 'a0', 'incl',
                           'K1', 'gamma', 'omega', 'omega_ast']}

class AstrometricBinary:

    def __init__(self, source=None):

        self._burnin = {}
        self._lnprob_cutoff = {}

        #Primary mass estimate (Msun) and its 1-sigma uncertainty, set with
        #set_M1. Needed for the flux ratio eps=F2/F1 (see set_M1); not used
        #by any of the fits themselves
        self._M1 = None
        self._M1_err = None

        if source is not None:
            self.source = source

    def load_ast_direct(self, t_ast_yr, psi, plx_factor, ast_obs, ast_err, ra0=None, dec0=None):

        self.t_ast_yr = t_ast_yr
        self.psi = psi
        self.plx_factor = plx_factor
        self.ast_obs = ast_obs
        self.ast_err = ast_err

        self.ra0 = ra0
        self.dec0 = dec0

    def load_ast(self, path, source):

        srcs = gaia_data.by_source(path)
        self.df_ast = srcs[source]
        self.source = source

        t_ast_yr, psi, plx_factor, ast_obs, ast_err, binned = gaia_data.to_gaiamock_arrays(self.df_ast)

        print(f"CCD rows in        : {len(self.df_ast)}")
        print(f"transits out       : {len(binned)}  ({binned.n_ccd.min()}-{binned.n_ccd.max()} CCDs each)")
        print(f"baseline           : {t_ast_yr.max() - t_ast_yr.min():.2f} yr")
        print(f"median per-CCD err : {self.df_ast.centroid_pos_error_al.median():.4f} mas")
        print(f"median binned err  : {np.median(ast_err):.4f} mas")
        print(f"AL range           : {ast_obs.min():.1f} to {ast_obs.max():.1f} mas")

        self.t_ast_yr = t_ast_yr
        self.psi = psi
        self.plx_factor = plx_factor
        self.ast_obs = ast_obs
        self.ast_err = ast_err
        self.binned = binned

    def load_rv(self, path, subtract_ref=True, offset_groups=None):

        '''
        Read a single-lined RV table (JD, RV1, RV1_err, Instrument columns,
        matching binaryspectra's df_rv) into self.df_rv

        JD is shifted to days since DR4_REF_JD, not a free time_offset --
        run_ast_rv_mcmc shares phi_p between the ast and RV halves of theta,
        which is only physically correct if both are measured from the same
        origin as t_ast_yr (see gaiamock.rescale_times_astrometry)

        Instrument is never changed. The offset_group column says which RV
        offset each row gets: 0 for the reference instrument (the one with
        the most RVs, which carries gamma) and 1..N-1 for the instruments in
        self.offset_instruments[1:]. An instrument with a single RV has no
        constraint on its own offset, so it goes in group 0 and is assumed
        to have no offset relative to the reference

        offset_groups is an optional dict {instrument: instrument} to tie
        instruments together, e.g. {'CHIRON_2019': 'CHIRON'} gives the
        CHIRON_2019 rows the CHIRON offset
        '''

        if isinstance(path, pd.core.frame.DataFrame):
            self.df_rv = path.copy()
        else:
            self.df_rv = pd.read_csv(path)

        if subtract_ref:
            self.df_rv['JD'] = self.df_rv.JD - DR4_REF_JD

        self.instrument_list = self.df_rv.Instrument.value_counts().index

        if offset_groups is None:
            offset_groups = {}

        #Instrument whose offset each row uses, after applying offset_groups
        offset_instrument = []
        for instrument in self.df_rv.Instrument.values:
            if instrument in offset_groups:
                offset_instrument.append(offset_groups[instrument])
            else:
                offset_instrument.append(instrument)
        offset_instrument = np.array(offset_instrument)

        vc = pd.Series(offset_instrument).value_counts()

        #Reference instrument first, then every instrument with at least
        #two RVs. Singletons are left out, so their rows stay in group 0
        self.offset_instruments = [vc.index[0]]
        for instrument in vc.index[1:]:
            if vc[instrument] >= 2:
                self.offset_instruments.append(instrument)

        offset_group = np.zeros(len(self.df_rv), dtype=int)
        for i in range(len(self.offset_instruments)):
            offset_group[offset_instrument == self.offset_instruments[i]] = i
        self.df_rv['offset_group'] = offset_group

    def _rv_offset_cols(self):

        #Chain column names for the RV offsets, in theta order
        return [ f'rv_offset_{instrument}' for instrument in self.offset_instruments[1:] ]

    def plot_raw_ast(self):

        fig, ax = plt.subplots(1, 3, figsize=(16, 5))
        fig.subplots_adjust(top=.90, right=.98)
        for a in ax:
            a = plotutils.plotparams(a)

        ax[0].errorbar(self.t_ast_yr, self.ast_obs, yerr=self.ast_err,
                       marker='o', color='black', markeredgecolor='none', alpha=0.8,
                       ls='')
        ax[1].scatter(self.t_ast_yr, self.psi, marker='o', color='black', edgecolor='none', alpha=0.8)
        ax[2].scatter(self.t_ast_yr, self.plx_factor, marker='o', color='black', edgecolor='none', alpha=0.8)

        ax[0].set_xlabel("t_ast_yr", fontsize=15)
        ax[0].set_ylabel("along-scan position [mas]", fontsize=15)
        ax[1].set_xlabel("t_ast_yr", fontsize=15)
        ax[1].set_ylabel("scan angle psi [rad]", fontsize=15)
        ax[2].set_xlabel("t_ast_yr", fontsize=15)
        ax[2].set_ylabel("parallax factor", fontsize=15)

        fig.suptitle(f"Gaia ({self.source}) epoch astrometry, {len(self.t_ast_yr)} transits")

    def get_initial_solution(self, p_min=100, p_max=1e4, reject_outlier=True,
                             optimizer=None, verbose=True):

        '''
        Fit the nonlinear parameters (P, phi_p, ecc) with gaiamock, solve the
        nine linear parameters, and store the 12-parameter Thiele-Innes vector
        p0 used to initialize the MCMC walkers

        default optimizer is periodogram_multistart
        '''

        L = np.array([p_min, 0.0, 0.0]) #Lower bound on p, phi_p, ecc
        U = np.array([p_max, 2*np.pi, 0.99]) #upper bound on p, phi_p, ecc

        #gives nonlinear parameters
        theta = gaiamock.fit_orbital_solution_nonlinear(
                self.t_ast_yr, self.psi, self.plx_factor,
                self.ast_obs, self.ast_err, c_funcs,
                L=L, U=U, reject_outlier=reject_outlier,
                optimizer=optimizer)

        period, phi_p, ecc = theta 

        #Uses the resulting nonlinear params to get linear params
        chi2, mu = gaiamock.get_astrometric_chi2(
                self.t_ast_yr, self.psi, self.plx_factor,
                self.ast_obs, self.ast_err,
                P=period, phi_p=phi_p, ecc=ecc, c_funcs=c_funcs,
                reject_outlier=reject_outlier)

        ra_off, pmra, dec_off, pmdec, plx, B, G, A, F = mu

        self.p0 = np.array([ra_off, dec_off, plx, pmra, pmdec,
                            period, ecc, phi_p, A, B, F, G])
        self.p0_chi2 = chi2
        self._period_bounds = (p_min, p_max)
        self._reject_outlier = reject_outlier

        if verbose:
            a0, Omega, w, incl = gaiamock.get_Campbell_elements(A=A, B=B, F=F, G=G)
            print(f"P = {period:.4f} d, ecc = {ecc:.4f}, phi_p = {phi_p:.4f}, chi2 = {chi2:.2f}")
            print(f"plx = {plx:.4f} mas, pmra = {pmra:.4f}, pmdec = {pmdec:.4f} mas/yr")
            print(f"a0 = {a0:.3f} mas, Omega = {np.degrees(Omega):.1f} deg, "
                  f"omega = {np.degrees(w):.1f} deg, incl = {np.degrees(incl):.1f} deg")

        return self.p0

    def run_ast_mcmc(self, niters=5000, nwalkers=48, pos_scatter=1e-3,
                     **lnprob_kwargs):

        '''
        MCMC sampling of the 12-parameter Thiele-Innes model with emcee,
        starting the walkers in a ball around the nonlinear solution p0
        '''

        if not hasattr(self, 'p0'):
            self.get_initial_solution()

        lnprob_kwargs.setdefault('period_min', self._period_bounds[0])
        lnprob_kwargs.setdefault('period_max', self._period_bounds[1])
        lnprob_kwargs.setdefault('reject_outlier', self._reject_outlier)

        ast_data = mcmc_functions.package_ast_data(
                self.t_ast_yr, self.psi, self.plx_factor,
                self.ast_obs, self.ast_err)

        ndim = len(self.p0)
        scale = pos_scatter*np.maximum(np.abs(self.p0), 1e-2)
        pos = self.p0 + scale*np.random.randn(nwalkers, ndim)

        #Redraw any walkers that scattered outside the prior
        for i in range(nwalkers):
            while np.isinf(mcmc_functions.lnprior_ast(
                    pos[i],
                    period_min=lnprob_kwargs['period_min'],
                    period_max=lnprob_kwargs['period_max'])):
                pos[i] = self.p0 + scale*np.random.randn(ndim)

        self.ast_sampler = emcee.EnsembleSampler(
                nwalkers, ndim, mcmc_functions.lnprob_ast,
                args=(ast_data, c_funcs),
                kwargs=lnprob_kwargs)

        self.ast_sampler.run_mcmc(pos, niters, progress=True)

    def run_rv_mcmc(self, guess, niters=5000, nwalkers=48, pos_scatter=1e-3,
                    **lnprob_kwargs):

        '''
        MCMC sampling of the single-lined RV orbit with emcee, starting the
        walkers in a ball around guess = (K1, gamma, phi_p, ecc, omega, period)

        One RV offset per instrument in self.offset_instruments[1:] is
        appended to theta, starting at zero. gamma is the reference
        instrument's systemic velocity. Offset walkers start with a 0.2 km/s spread
        '''

        K1, gamma, phi_p, ecc, omega, period = guess
        x = np.sqrt(ecc)*np.cos(omega)
        y = np.sqrt(ecc)*np.sin(omega)

        n_offsets = len(self.offset_instruments) - 1
        p0 = np.concatenate([[K1, gamma, phi_p, x, y, period], np.zeros(n_offsets)])

        lnprob_kwargs.setdefault('period_min', 10)
        lnprob_kwargs.setdefault('period_max', 1e4)
        lnprob_kwargs.setdefault('rv_offset_sigma', 1.5)

        ndim = len(p0)
        scale = pos_scatter*np.maximum(np.abs(p0), 1e-2)
        #Offsets start at zero, so give their walkers a fixed 0.2 km/s spread
        #instead of a fraction of p0
        scale[6:] = 0.2
        pos = p0 + scale*np.random.randn(nwalkers, ndim)

        #Redraw any walkers that scattered outside the prior
        for i in range(nwalkers):
            while np.isinf(mcmc_functions.lnprior_rv(
                    pos[i],
                    period_min=lnprob_kwargs['period_min'],
                    period_max=lnprob_kwargs['period_max'])):
                pos[i] = p0 + scale*np.random.randn(ndim)

        rv_data = (self.df_rv.JD.values, self.df_rv.RV1.values,
                   self.df_rv.RV1_err.values, self.df_rv.offset_group.values)

        self.rv_sampler = emcee.EnsembleSampler(
                nwalkers, ndim, mcmc_functions.lnprob_rv,
                args=rv_data,
                kwargs=lnprob_kwargs)

        self.rv_sampler.run_mcmc(pos, niters, progress=True)

    def run_ast_rv_mcmc(self, rv_guess, niters=5000, nwalkers=48, pos_scatter=1e-3,
                        **lnprob_kwargs):

        '''
        Joint MCMC sampling of the astrometric 12-parameter Thiele-Innes
        model and the single-lined RV orbit with emcee. period, ecc, and
        phi_p are shared with the astrometric solution rather than fit
        twice; rv_guess = (K1, gamma, omega) supplies the three RV-only
        parameters, starting the walkers in a ball around
        p0 = [self.p0, K1, gamma, omega]

        omega is a free parameter tied to the astrometric solution mod pi
        (not fit twice either, but not fixed) -- see the note in
        mcmc_functions.lnprior_ast_rv for why astrometry alone can't pin
        down omega vs omega+pi

        One RV offset per instrument in self.offset_instruments[1:] is
        appended after omega, starting at zero with a 0.2 km/s walker
        spread, as in run_rv_mcmc
        '''

        if not hasattr(self, 'p0'):
            self.get_initial_solution()

        K1, gamma, omega = rv_guess
        n_offsets = len(self.offset_instruments) - 1
        p0 = np.concatenate([self.p0, [K1, gamma, omega], np.zeros(n_offsets)])

        lnprob_kwargs.setdefault('period_min', self._period_bounds[0])
        lnprob_kwargs.setdefault('period_max', self._period_bounds[1])
        lnprob_kwargs.setdefault('reject_outlier', self._reject_outlier)
        lnprob_kwargs.setdefault('omega_tol', 0.2)
        lnprob_kwargs.setdefault('rv_offset_sigma', 1.5)

        ast_data = mcmc_functions.package_ast_data(
                self.t_ast_yr, self.psi, self.plx_factor,
                self.ast_obs, self.ast_err)

        rv_data = (self.df_rv.JD.values, self.df_rv.RV1.values,
                   self.df_rv.RV1_err.values, self.df_rv.offset_group.values)

        ndim = len(p0)
        scale = pos_scatter*np.maximum(np.abs(p0), 1e-2)
        #Offsets start at zero, so give their walkers a fixed 0.2 km/s spread
        #instead of a fraction of p0
        scale[15:] = 0.2
        pos = p0 + scale*np.random.randn(nwalkers, ndim)

        #Redraw any walkers that scattered outside the prior
        for i in range(nwalkers):
            while np.isinf(mcmc_functions.lnprior_ast_rv(
                    pos[i],
                    period_min=lnprob_kwargs['period_min'],
                    period_max=lnprob_kwargs['period_max'],
                    omega_tol=lnprob_kwargs['omega_tol'])):
                pos[i] = p0 + scale*np.random.randn(ndim)

        self.ast_rv_sampler = emcee.EnsembleSampler(
                nwalkers, ndim, mcmc_functions.lnprob_ast_rv,
                args=(ast_data, rv_data, c_funcs),
                kwargs=lnprob_kwargs)

        self.ast_rv_sampler.run_mcmc(pos, niters, progress=True)

    def get_burnin(self, which='ast_sampler'):
        return self._burnin.get(which, 0)

    def set_burnin(self, which, value):
        self._burnin[which] = value

    def get_lnprob_cutoff(self, which='ast_sampler'):
        return self._lnprob_cutoff.get(which, -np.inf)

    def set_lnprob_cutoff(self, which, value):
        self._lnprob_cutoff[which] = value

    def set_M1(self, value, err=None):

        '''
        Set the primary mass estimate M1 (Msun), from e.g. a spectroscopic
        or isochrone analysis, with optional 1-sigma uncertainty err. M1 is
        not a fit parameter -- it's the external input needed to turn the
        astrometric+RV constraint a1-a0 into the flux ratio eps=F2/F1 (see
        _get_ast_rv_mcmc_chain): the spectroscopic mass function gives M2
        for an assumed M1, the total mass gives a_rel, and
        eps/(1+eps) = (a1-a0)/a_rel

        err=None means M1 is treated as exact; otherwise M1 is drawn from
        N(value, err) per chain sample so its uncertainty propagates
        '''

        if value <= 0:
            raise ValueError('M1 must be positive')
        if err is not None and err < 0:
            raise ValueError('M1 err must be non-negative')

        self._M1 = value
        self._M1_err = err

    def get_M1(self):
        '''Return (M1, M1_err), both None if set_M1 has not been called'''
        return self._M1, self._M1_err

    def _draw_M1(self, n, rng=None):

        '''
        n draws of M1 (Msun) for propagating the M1 uncertainty through a
        chain: a constant array if no err was set, N(M1, err) otherwise
        (clipped to be positive). Raises if set_M1 has not been called
        '''

        if self._M1 is None:
            raise ValueError('M1 not set -- call set_M1(value, err) first')

        if self._M1_err is None or self._M1_err == 0:
            return np.full(n, self._M1, dtype=float)

        if rng is None:
            rng = np.random.default_rng()

        M1 = rng.normal(self._M1, self._M1_err, size=n)
        return np.clip(M1, 1e-3, None)

    def _get_flat_mcmc_samples(self, which='ast_sampler'):

        if hasattr(self, '_mcmc_chain_path'):
            if which != self.loaded_samples_name:
                raise NotImplementedError
            lnprob = self.loaded_lnprob
            samples = self.loaded_samples
        else:
            sampler = getattr(self, which)
            lnprob = sampler.lnprobability.copy()
            samples = sampler.get_chain(discard=0, thin=1)

        burnin = self.get_burnin(which)
        lnprob_cutoff = self.get_lnprob_cutoff(which)
        thin = 1

        samples = samples[burnin:, :, :][::thin, :, :] #n_steps, #n_walkers, #n_dim
        lnprob = lnprob[:, burnin:][:, ::thin] #n_walkers, #n_steps
        lnprob = lnprob.T #n_steps, #n_walkers

        samples_flat = samples.reshape(-1, samples.shape[2]) #nsteps*nwalkers, n_dim

        lnprob_flat = lnprob.reshape(-1) #n_steps*n_walkers

        lnprob_inds = np.where(lnprob_flat > lnprob_cutoff)[0]
        samples = samples_flat[lnprob_inds]
        lnprob = lnprob_flat[lnprob_inds]

        return samples, lnprob

    def save_mcmc_chain(self, outfile, full=True, which='ast_sampler'):

        if full:
            sampler = getattr(self, which)
            lnprob = sampler.lnprobability.copy()
            samples = sampler.get_chain(discard=0, thin=1)
        else:
            samples, lnprob = self._get_flat_mcmc_samples(which=which)

        with open(outfile, 'wb') as p:
            pickle.dump((samples, lnprob), p)

    def load_mcmc_chain(self, infile, which='ast_sampler'):

        with open(infile, 'rb') as p:
            samples, lnprob = pickle.load(p)

        self.loaded_samples = samples
        self.loaded_lnprob = lnprob
        self._mcmc_chain_path = infile
        self.loaded_samples_name = which

    def plot_lnprob(self, ax=None, savefig=None, which='ast_sampler'):

        fig, ax, created_fig = plotutils.fig_init(ax=ax, figsize=(9, 6))

        if hasattr(self, '_mcmc_chain_path'):
            lnprob = self.loaded_lnprob
        else:
            lnprob = getattr(self, which).lnprobability.copy()

        burnin = self.get_burnin(which)
        lnprob_cutoff = self.get_lnprob_cutoff(which)
        thin = 1

        lnprob = lnprob[:, burnin:][:, ::thin]
        lnprob[lnprob < lnprob_cutoff] = np.nan

        for i in range(lnprob.shape[0]):
            ax.plot(np.arange(len(lnprob[i, :]))+burnin, lnprob[i,:], lw=1, alpha=0.6, rasterized=True)

        ax.set_xlabel('Iterations', fontsize=20)
        ax.set_ylabel('lnprob', fontsize=20)

        return plotutils.plt_return(created_fig, fig, ax, savefig)

    def get_mcmc_chain(self, which='ast_sampler'):

        if which == 'ast_sampler':
            return self._get_ast_mcmc_chain(which=which)
        elif which == 'rv_sampler':
            return self._get_rv_mcmc_chain(which=which)
        elif which == 'ast_rv_sampler':
            return self._get_ast_rv_mcmc_chain(which=which)
        else:
            raise ValueError(f'which {which} sampler not recognized')

    def _get_ast_mcmc_chain(self, which='ast_sampler'):

        samples, lnprob = self._get_flat_mcmc_samples(which=which)

        ast_samples = pd.DataFrame(samples, columns=mcmc_cols)

        #Periastron time in days relative to the reference epoch
        ast_samples['Tp'] = ( ast_samples.phi_p.values *
                              ast_samples.period.values / (2*np.pi) )

        #Campbell elements, following Halbwachs+2023 (angles in radians)
        a0, Omega, w, incl = gaiamock.get_Campbell_elements(
                A=ast_samples.A.values, B=ast_samples.B.values,
                F=ast_samples.F.values, G=ast_samples.G.values)

        ast_samples['a0'] = a0
        ast_samples['Omega'] = Omega
        ast_samples['omega'] = w
        ast_samples['incl'] = incl

        #degree versions of the angle columns
        ast_samples['phi_p_deg'] = np.degrees(ast_samples.phi_p.values)
        ast_samples['Omega_deg'] = np.degrees(ast_samples.Omega.values)
        ast_samples['omega_deg'] = np.degrees(ast_samples.omega.values)
        ast_samples['incl_deg'] = np.degrees(ast_samples.incl.values)

        #Astrometric mass function in Msun
        ast_samples['fM'] = ( (ast_samples.a0.values/ast_samples.plx.values)**3 /
                              (ast_samples.period.values/365.25)**2 )

        #Predicted K1 (km/s) for a dark companion (eps=F2/F1=0): the
        #photocenter is the primary, so a0=a1 and
        #K1 = 2*pi*a1*sin(i)/(P*sqrt(1-e^2)). a1=a0/plx in AU, P in days,
        #and AU_PER_DAY_KMS converts AU/day to km/s. Compare to the K1
        #measured from the RVs -- K1_meas/K1_pred = a1/a0 >= 1, growing with
        #the companion's light fraction
        ast_samples['K1_pred'] = ( AU_PER_DAY_KMS * 2*np.pi *
                                   (ast_samples.a0.values/ast_samples.plx.values) *
                                   np.sin(ast_samples.incl.values) /
                                   (ast_samples.period.values *
                                    np.sqrt(1-ast_samples.ecc.values**2)) )

        return ast_samples, lnprob

    def _get_rv_mcmc_chain(self, which='rv_sampler'):

        samples, lnprob = self._get_flat_mcmc_samples(which=which)

        rv_samples = pd.DataFrame(samples, columns=mcmc_cols_rv+self._rv_offset_cols())

        rv_samples['ecc'] = ( np.square(rv_samples.x.values) +
                              np.square(rv_samples.y.values) )
        rv_samples['omega'] = np.arctan2(rv_samples.y.values, rv_samples.x.values)

        #degree versions of the angle columns
        rv_samples['phi_p_deg'] = np.degrees(rv_samples.phi_p.values)
        rv_samples['omega_deg'] = np.degrees(rv_samples.omega.values)

        #Time of periastron passage
        rv_samples['T0'] = rv_samples.phi_p.values * rv_samples.period.values / (2*np.pi)

        #Spectroscopic mass function in Msun, P in days and K1 in km/s
        #(1.0361e-7 = 1 day * (1 km/s)^3 / (2*pi*G), converted to Msun)
        rv_samples['fM'] = ( 1.0361e-7 * rv_samples.period.values *
                             rv_samples.K1.values**3 *
                             (1 - rv_samples.ecc.values**2)**1.5 )

        return rv_samples, lnprob

    def _get_ast_rv_mcmc_chain(self, which='ast_rv_sampler'):

        samples, lnprob = self._get_flat_mcmc_samples(which=which)

        ast_rv_samples = pd.DataFrame(samples, columns=mcmc_cols_ast_rv+self._rv_offset_cols())

        #Periastron time in days relative to the reference epoch
        ast_rv_samples['Tp'] = ( ast_rv_samples.phi_p.values *
                                 ast_rv_samples.period.values / (2*np.pi) )

        #Campbell elements from the TI elements (Halbwachs+2023). omega_ast is
        #the TI-implied argument of periapsis -- distinct from the free RV
        #omega column, which is only tied to omega_ast mod pi (see
        #mcmc_functions.lnprior_ast_rv), not fixed equal to it
        a0, Omega, omega_ast, incl = gaiamock.get_Campbell_elements(
                A=ast_rv_samples.A.values, B=ast_rv_samples.B.values,
                F=ast_rv_samples.F.values, G=ast_rv_samples.G.values)

        ast_rv_samples['a0'] = a0
        ast_rv_samples['Omega'] = Omega
        ast_rv_samples['omega_ast'] = omega_ast
        ast_rv_samples['incl'] = incl

        #degree versions of the angle columns
        ast_rv_samples['phi_p_deg'] = np.degrees(ast_rv_samples.phi_p.values)
        ast_rv_samples['Omega_deg'] = np.degrees(ast_rv_samples.Omega.values)
        ast_rv_samples['omega_deg'] = np.degrees(ast_rv_samples.omega.values)
        ast_rv_samples['omega_ast_deg'] = np.degrees(ast_rv_samples.omega_ast.values)
        ast_rv_samples['incl_deg'] = np.degrees(ast_rv_samples.incl.values)

        #Astrometric mass function in Msun
        ast_rv_samples['fM'] = ( (ast_rv_samples.a0.values/ast_rv_samples.plx.values)**3 /
                                 (ast_rv_samples.period.values/365.25)**2 )

        #Spectroscopic mass function in Msun, P in days and K1 in km/s
        #(1.0361e-7 = 1 day * (1 km/s)^3 / (2*pi*G), converted to Msun)
        ast_rv_samples['fM_rv'] = ( 1.0361e-7 * ast_rv_samples.period.values *
                                    ast_rv_samples.K1.values**3 *
                                    (1 - ast_rv_samples.ecc.values**2)**1.5 )

        #Predicted K1 (km/s) for a dark companion (a0=a1), as in
        #_get_ast_mcmc_chain. Here K1 is fit in the same chain, so
        #K1/K1_pred = a1/a0 per sample is an internal consistency check
        #(the same information as a1_m_a0 below, expressed as a ratio)
        ast_rv_samples['K1_pred'] = ( AU_PER_DAY_KMS * 2*np.pi *
                                      (ast_rv_samples.a0.values/ast_rv_samples.plx.values) *
                                      np.sin(ast_rv_samples.incl.values) /
                                      (ast_rv_samples.period.values *
                                       np.sqrt(1-ast_rv_samples.ecc.values**2)) )

        #x, y aliases matching mcmc_cols_rv's naming, so plot_rv_orbit/rv_model
        #can use this chain the same way as the rv_sampler chain (phi_p is
        #already shared, see run_ast_rv_mcmc). x, y use the free RV omega
        #(not omega_ast), matching what the likelihood evaluated
        ast_rv_samples['x'] = ( np.sqrt(ast_rv_samples.ecc.values) *
                                np.cos(ast_rv_samples.omega.values) )
        ast_rv_samples['y'] = ( np.sqrt(ast_rv_samples.ecc.values) *
                                np.sin(ast_rv_samples.omega.values) )

        #Companion mass, if a primary mass estimate has been set: M1 is
        #drawn per sample (constant if no err was set, see set_M1/_draw_M1)
        #and M2 solves the spectroscopic mass function fM_rv with the
        #astrometric inclination. The rng seed is fixed so repeated calls
        #return the same chain; the M1 draws are stored as a column so the
        #derived quantities can be traced back to them
        if self._M1 is not None:
            rng = np.random.default_rng(0)
            ast_rv_samples['M1'] = self._draw_M1(len(ast_rv_samples), rng=rng)
            ast_rv_samples['M2'] = utils.M2_from_mass_function(
                    ast_rv_samples.fM_rv.values,
                    ast_rv_samples.M1.values,
                    np.sin(ast_rv_samples.incl.values))

            #Flux ratio eps=F2/F1 from the mass ratio q=M2/M1 and
            #r=K1/K1_pred=a1/a0 (sin i cancels in r). With the companion's
            #mass fraction B=q/(1+q) and light fraction beta=eps/(1+eps),
            #a1=B*a_rel and a0=(B-beta)*a_rel, so r=B/(B-beta) and
            #eps = q*(r-1)/(r+q). r=1 is a dark companion; r<1 gives eps<0,
            #which no flux ratio can produce -- left unclipped so tension
            #between the astrometric a0 and the RV a1 shows up in the
            #posterior. Assumes B>beta (see the a1_m_a0 note below)
            q = ast_rv_samples.M2.values / ast_rv_samples.M1.values
            r = ast_rv_samples.K1.values / ast_rv_samples.K1_pred.values
            ast_rv_samples['q'] = q
            ast_rv_samples['eps'] = q*(r-1)/(r+q)

        #a1 - a0 (AU) is a joint constraint on the flux ratio eps=F2/F1 and
        #M1, not eps alone -- it equals a_rel*eps/(1+eps) only when the
        #companion's mass fraction exceeds its light fraction (a1 > B2*a_rel,
        #the dark/faint-companion regime this project targets); getting eps
        #itself needs a_rel, which needs an assumed M1 (no K2 to get it from)
        a1 = (ast_rv_samples.K1.values*u.km/u.s)*(ast_rv_samples.period.values*u.day)*np.sqrt(1-ast_rv_samples.ecc.values**2)/(2*np.pi*np.sin(ast_rv_samples.incl.values))
        a1 = a1.to('AU').value
        a0_au = ast_rv_samples.a0.values / ast_rv_samples.plx.values
        ast_rv_samples['a1_m_a0'] = a1 - a0_au

        return ast_rv_samples, lnprob

    def get_orbit_solution(self, which='ast_sampler'):

        '''
        Return the adopted orbit parameters as a pandas Series: the median of
        the MCMC chain if one exists, and the nonlinear solution p0 otherwise
        '''

        if hasattr(self, which) or hasattr(self, '_mcmc_chain_path'):
            ast_samples, lnprob = self.get_mcmc_chain(which=which)
            return ast_samples.median()

        sol = pd.Series(self.p0, index=mcmc_cols)
        sol['Tp'] = sol.phi_p*sol.period/(2*np.pi)
        a0, Omega, w, incl = gaiamock.get_Campbell_elements(
                A=sol.A, B=sol.B, F=sol.F, G=sol.G)
        sol['a0'], sol['Omega'], sol['omega'], sol['incl'] = a0, Omega, w, incl
        sol['fM'] = (sol.a0/sol.plx)**3/(sol.period/365.25)**2

        #degree versions of the angle columns
        sol['phi_p_deg'] = np.degrees(sol.phi_p)
        sol['Omega_deg'] = np.degrees(sol.Omega)
        sol['omega_deg'] = np.degrees(sol.omega)
        sol['incl_deg'] = np.degrees(sol.incl)

        return sol

    def _get_orbit_position(self, t_ast_yr, sol):

        '''
        Orbit-only photocenter position without position-offset, proper motion, or
        parallax terms at the given times. Uses Thiele-Innes elements and p, e, phi_p.
        Used for both the smooth model curve and the epoch-time positions
        '''

        #returns x, y
        return gaiamock.photocenter_orbit_2d_from_thiele_innes(
                t_ast_yr=t_ast_yr, parallax=sol.plx, period=sol.period,
                Tp=sol.Tp, ecc=sol.ecc, A=sol.A, B=sol.B, F=sol.F, G=sol.G,
                c_funcs=c_funcs)

    def _get_epoch_residuals_mas(self, sol, reject_outlier=False):

        '''
        Along-scan residual (data - model) of the adopted solution, in mas,
        at the observed epochs. This is the single source of truth for the
        residual: it wraps gaiamock.get_astrometric_residuals_12par, the same
        C-backed residual used by the MCMC likelihood and by
        plot_ast_residuals, and just rescales its normalized ((model-data)/err)
        output back to mas

        Defaults to reject_outlier=False regardless of what the fit used --
        reject_outlier is a fitting-time robustness choice (drop whichever
        epoch is currently worst so it can't drag the solution around); a
        diagnostic plot should show the true residual at every epoch,
        including whichever one the fit chose to downweight, or it hides the
        very outlier the plot exists to reveal
        '''

        resid_norm = gaiamock.get_astrometric_residuals_12par(
                self.t_ast_yr, self.psi, self.plx_factor,
                self.ast_obs, self.ast_err,
                theta_array=sol[mcmc_cols].values, c_funcs=c_funcs,
                reject_outlier=reject_outlier)

        #Gaiamock returns residuals as model - data, I use the data-model convention
        resid_norm = -1*resid_norm

        #Gaiamock also normalizes the residuals by the uncertainty 
        resid = resid_norm * self.ast_err

        return resid

    def plot_ast_orbit(self, ax=None, savefig=None, which='ast_sampler'):

        '''
        Plot the projected sky-plane orbit of the photocenter with the epoch
        astrometry, in the style of gaiamock.plot_2d_orbit_and_residuals
        '''

        fig, ax, created_fig = plotutils.fig_init(ax=ax, figsize=(8, 8))

        sol = self.get_orbit_solution(which=which)

        t_grid = np.linspace(self.t_ast_yr.min(),
                             self.t_ast_yr.min() + sol.period/365.25, 1000)
        #This is the function that calculates the orbit-only photocenter track
        x_curve, y_curve = self._get_orbit_position(t_grid, sol)
        ax.plot(x_curve, y_curve, color='xkcd:red', lw=2, zorder=1)

        #Mark periastron and connect it to the center of mass
        x_peri, y_peri = self._get_orbit_position(np.array([sol.Tp/365.25]), sol)
        ax.plot([0, x_peri[0]], [0, y_peri[0]], color='gray', lw=1, ls='-') #0,0 is the center of mass
        ax.scatter(x_peri, y_peri, marker='s', color='gray', zorder=3)

        
        """
        we want to show the data on this plot... but the data is in 1D
        we can get the 2D positions of the orbit at time t with the TI elements
        This is x_epoch and y_epoch

        but this is just the model evaluated at times t, we need to show the data at time t

        we can get the residuals from the 12 param solution, and project the residuals into
        the x and y components using the scan angle. We then shift the model points at time t
        by the projected residuals at time t to get the data
        """
        x_data, y_data = self._get_orbit_position(self.t_ast_yr, sol)
        resid = self._get_epoch_residuals_mas(sol)

        ax.scatter(x_data + resid*np.sin(self.psi),
                   y_data + resid*np.cos(self.psi),
                   marker='o', color='black', edgecolor='none', s=25, zorder=2)

        #Epoch-level error bars along the scan direction
        for j in range(len(resid)):
            x1 = x_data[j] + np.sin(self.psi[j])*(resid[j] + self.ast_err[j])
            x2 = x_data[j] + np.sin(self.psi[j])*(resid[j] - self.ast_err[j])
            y1 = y_data[j] + np.cos(self.psi[j])*(resid[j] + self.ast_err[j])
            y2 = y_data[j] + np.cos(self.psi[j])*(resid[j] - self.ast_err[j])
            ax.plot([x1, x2], [y1, y2], color='black', lw=1)

        ax.set_xlabel(r'$\Delta\alpha^*\ \rm{[mas]}$', fontsize=25)
        ax.set_ylabel(r'$\Delta\delta\ \rm{[mas]}$', fontsize=25)
        ax.invert_xaxis()

        return plotutils.plt_return(created_fig, fig, ax, savefig)

    def _get_parallax_factors_radec(self, t_ast_yr):

        '''
        2D parallax factors in RA and Dec at arbitrary times, from the Earth
        barycentric ephemeris. Reproduces the Gaia along-scan factors to <1%
        (the difference is Gaia's offset from the geocenter at L2)
        '''
        if hasattr(self, 'df_ast'):
            ra = np.radians(self.df_ast.ra0.iloc[0])
            dec = np.radians(self.df_ast.dec0.iloc[0])
        else:
            ra = self.ra0
            dec = self.dec0

        jd = DR4_REF_JD + np.asarray(t_ast_yr)*365.25
        pos = get_body_barycentric('earth', Time(jd, format='jd', scale='tcb'))
        X = pos.x.to_value('AU')
        Y = pos.y.to_value('AU')
        Z = pos.z.to_value('AU')

        f_ra = X*np.sin(ra) - Y*np.cos(ra)
        f_dec = ( X*np.cos(ra)*np.sin(dec) + Y*np.sin(ra)*np.sin(dec) -
                  Z*np.cos(dec) )

        return f_ra, f_dec

    def plot_ast_trajectory(self, ax=None, savefig=None, which='ast_sampler',
                            n_grid=2000):

        '''
        Plot the full on-sky trajectory of the photocenter, combining the
        position offset, proper motion, parallax, and orbital motion
        '''

        fig, ax, created_fig = plotutils.fig_init(ax=ax, figsize=(8, 8))

        sol = self.get_orbit_solution(which=which)

        t_grid = np.linspace(self.t_ast_yr.min(), self.t_ast_yr.max(), n_grid)
        x_orb, y_orb = self._get_orbit_position(t_grid, sol)
        f_ra, f_dec = self._get_parallax_factors_radec(t_grid)

        x_curve = sol.ra_off + sol.pmra*t_grid + sol.plx*f_ra + x_orb
        y_curve = sol.dec_off + sol.pmdec*t_grid + sol.plx*f_dec + y_orb

        ax.plot(x_curve, y_curve, color='xkcd:red', lw=1.5, zorder=1)

        #Epoch positions from the model, offset by the along-scan residuals
        x_data, y_data = self._get_orbit_position(self.t_ast_yr, sol)
        resid = self._get_epoch_residuals_mas(sol)
        f_ra_epoch, f_dec_epoch = self._get_parallax_factors_radec(self.t_ast_yr)

        x_data += ( sol.ra_off + sol.pmra*self.t_ast_yr + sol.plx*f_ra_epoch )
        y_data += ( sol.dec_off + sol.pmdec*self.t_ast_yr + sol.plx*f_dec_epoch )

        ax.scatter(x_data + resid*np.sin(self.psi),
                   y_data + resid*np.cos(self.psi),
                   marker='o', color='black', edgecolor='none', s=25, zorder=2)

        ax.set_xlabel(r'$\Delta\alpha^*\ \rm{[mas]}$', fontsize=20)
        ax.set_ylabel(r'$\Delta\delta\ \rm{[mas]}$', fontsize=20)
        ax.invert_xaxis()

        return plotutils.plt_return(created_fig, fig, ax, savefig)

    def plot_ast_orbit_ra(self, ax=None, savefig=None, which='ast_sampler'):

        '''
        Plot the orbit-only photocenter motion in RA against time, with the
        epoch measurements projected along their scan directions
        '''

        fig, ax, created_fig = plotutils.fig_init(ax=ax, figsize=(10, 5))

        sol = self.get_orbit_solution(which=which)

        t_grid = np.linspace(self.t_ast_yr.min(), self.t_ast_yr.max(), 1000)
        x_curve, y_curve = self._get_orbit_position(t_grid, sol)

        ax.plot(t_grid, x_curve, color='xkcd:red', lw=2, zorder=1)

        x_epoch, y_epoch = self._get_orbit_position(self.t_ast_yr, sol)
        resid = self._get_epoch_residuals_mas(sol)

        ax.errorbar(self.t_ast_yr, x_epoch + resid*np.sin(self.psi),
                    yerr=np.abs(self.ast_err*np.sin(self.psi)),
                    marker='o', color='black', markeredgecolor='none',
                    ls='', zorder=2)

        ax.set_xlabel('Time [yr]', fontsize=20)
        ax.set_ylabel(r'$\Delta\alpha^*\ \rm{[mas]}$', fontsize=20)

        return plotutils.plt_return(created_fig, fig, ax, savefig)

    def plot_ast_orbit_dec(self, ax=None, savefig=None, which='ast_sampler'):

        '''
        Plot the orbit-only photocenter motion in Dec against time, with the
        epoch measurements projected along their scan directions
        '''

        fig, ax, created_fig = plotutils.fig_init(ax=ax, figsize=(10, 5))

        sol = self.get_orbit_solution(which=which)

        t_grid = np.linspace(self.t_ast_yr.min(), self.t_ast_yr.max(), 1000)
        x_curve, y_curve = self._get_orbit_position(t_grid, sol)

        ax.plot(t_grid, y_curve, color='xkcd:red', lw=2, zorder=1)

        x_epoch, y_epoch = self._get_orbit_position(self.t_ast_yr, sol)
        resid = self._get_epoch_residuals_mas(sol)

        ax.errorbar(self.t_ast_yr, y_epoch + resid*np.cos(self.psi),
                    yerr=np.abs(self.ast_err*np.cos(self.psi)),
                    marker='o', color='black', markeredgecolor='none',
                    ls='', zorder=2)

        ax.set_xlabel('Time [yr]', fontsize=20)
        ax.set_ylabel(r'$\Delta\delta\ \rm{[mas]}$', fontsize=20)

        return plotutils.plt_return(created_fig, fig, ax, savefig)

    def plot_ast_orbit_radec(self, savefig=None, which='ast_sampler'):

        fig, ax = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
        fig.subplots_adjust(top=.98, right=.98, hspace=0)

        self.plot_ast_orbit_ra(ax=ax[0], which=which)
        self.plot_ast_orbit_dec(ax=ax[1], which=which)

        ax[0].set_xlabel('')

        if savefig is not None:
            fig.savefig(savefig)
        else:
            plt.show()

    def plot_ast_residuals(self, ax=None, savefig=None, which='ast_sampler',
                           reject_outlier=False):

        '''
        Plot the along-scan residuals of the adopted solution vs time, in mas.

        Uses _get_epoch_residuals_mas, the same residual (data - model) used
        by the orbit/trajectory plots, so this plot and those are always
        showing the identical along-scan mismatch, just against time instead
        of nudging a 2D model curve

        Defaults to reject_outlier=False regardless of what the fit used --
        see the note in _get_epoch_residuals_mas for why a diagnostic plot
        should show every epoch's true residual rather than silently zeroing
        out whichever one the fit downweighted
        '''

        fig, ax, created_fig = plotutils.fig_init(ax=ax, figsize=(10, 5))

        sol = self.get_orbit_solution(which=which)

        resid = self._get_epoch_residuals_mas(sol, reject_outlier=reject_outlier)

        ax.axhline(0, color='gray', lw=1, ls='--', zorder=1)
        ax.errorbar(self.t_ast_yr, resid, yerr=self.ast_err,
                    marker='o', color='black', markeredgecolor='none',
                    ls='', zorder=2)

        ax.set_xlabel('Time [yr]', fontsize=20)
        ax.set_ylabel('Residuals [mas]', fontsize=20)

        return plotutils.plt_return(created_fig, fig, ax, savefig)

    def plot_5par_residuals(self, ax=None, savefig=None, binned=True):

        '''
        Plot the along-scan residuals of the best-fit 5-parameter (single-star:
        ra_off, pmra, dec_off, pmdec, plx) solution vs time, in mas -- a quick
        check of whether a 12-parameter orbital solution is even motivated by
        the data, before running the full MCMC

        Uses gaiamock's own 5-parameter linear solve
        (get_5par_solution_and_sigma_5d_max), then reconstructs the same
        design matrix to get the along-scan residuals (data - model); RUWE
        and reduced chi2 are annotated in the title as a quick significance
        check
        '''

        fig, ax, created_fig = plotutils.fig_init(ax=ax, figsize=(10, 5))

        ruwe, mu, sigma_mu, sigma5d_max = gaiamock.get_5par_solution_and_sigma_5d_max(
                t_ast_yr=self.t_ast_yr, psi=self.psi, plx_factor=self.plx_factor,
                ast_obs=self.ast_obs, ast_err=self.ast_err, binned=binned)

        #same design matrix as the internal 5-param linear solve; mu order
        #matches the columns here: ra_off, pmra, dec_off, pmdec, plx
        M = np.vstack([np.sin(self.psi), self.t_ast_yr*np.sin(self.psi),
                       np.cos(self.psi), self.t_ast_yr*np.cos(self.psi),
                       self.plx_factor]).T
        resid = self.ast_obs - np.dot(M, mu)

        nu = len(resid) - 5
        chi2_red = np.sum((resid/self.ast_err)**2) / nu

        ax.axhline(0, color='gray', lw=1, ls='--', zorder=1)
        ax.errorbar(self.t_ast_yr, resid, yerr=self.ast_err,
                    marker='o', color='black', markeredgecolor='none',
                    ls='', zorder=2)

        ax.set_xlabel('Time [yr]', fontsize=20)
        ax.set_ylabel('Residuals [mas]', fontsize=20)
        ax.set_title(r'5-par: $\chi^2_\nu$ = %.2f, RUWE = %.2f' % (chi2_red, ruwe),
                    fontsize=15)

        return plotutils.plt_return(created_fig, fig, ax, savefig)

    def plot_corner(self, which='ast_sampler', savefig=None, figsize=None,
                    thin=None, params=None, truths=None, **kwargs):

        '''
        Corner plot of any sampler's chain. params defaults to
        DEFAULT_CORNER_PARAMS[which]; labels and units come from
        CORNER_LABELS/CORNER_UNITS with any CORNER_LABEL_OVERRIDES[which]
        applied on top

        truths, if given, is a dict of {column_name: true_value} -- not every
        plotted column needs an entry, corner.corner skips the truth marker
        for any column left out

        plot_ast_corner, plot_rv_corner, and plot_ast_rv_corner are thin
        wrappers that fix which
        '''

        samples, lnprob = self.get_mcmc_chain(which=which)
        samples = samples.copy()

        if thin is not None:
            samples = samples[::thin]

        if params is None:
            params = list(DEFAULT_CORNER_PARAMS[which])
            if which != 'ast_sampler':
                params = params + self._rv_offset_cols()

        labels_dict = dict(CORNER_LABELS)
        labels_dict.update(CORNER_LABEL_OVERRIDES.get(which, {}))
        units_dict = dict(CORNER_UNITS)

        #RV offset labels depend on the instruments, so they're built here
        if hasattr(self, 'offset_instruments'):
            for instrument in self.offset_instruments[1:]:
                label = instrument.replace('_', r'\_')
                labels_dict[f'rv_offset_{instrument}'] = r'$\delta\rm{RV}_{\rm{'+label+r'}}\ \rm{[km/s]}$'
                units_dict[f'rv_offset_{instrument}'] = r'$\rm{[km/s]}$'

        labels = [ labels_dict.get(c, c) for c in params ]
        units = [ units_dict.get(c, '') for c in params ]

        samples = samples[params]

        if figsize is None:
            n = len(labels)+4
            figsize=(n,n)

        fig, ax = plt.subplots(samples.shape[1], samples.shape[1],
                               figsize=figsize)

        if truths is not None:
            kwargs.setdefault('truths', [truths.get(c, None) for c in params])
            kwargs.setdefault('truth_color', 'xkcd:red')

        fig = corner.corner(samples, labels=labels, fig=fig,
                            hist_kwargs=dict(lw=3, color='black'),
                            quantiles=[0.5],
                            label_kwargs=dict(fontsize=22),
                            **kwargs)

        for a in ax.reshape(-1):
            a = plotutils.plotparams(a)

        #Set titles
        for i in range(samples.shape[1]):

            med_val = np.median(samples[samples.columns[i]])
            lower = np.quantile(samples[samples.columns[i]], 0.16)
            upper = np.quantile(samples[samples.columns[i]], 0.84)

            lower_err = med_val - lower
            upper_err = upper - med_val

            try:
                title = plotutils.round_val_err(
                        med_val, lower_err, upper_err) + ' ' + units[i]
            except:
                title = 'title failed'

            ax[i,i].set_title(title, fontsize=12)

        if savefig is None:
            plt.show()
        else:
            fig.savefig(savefig)

    def plot_ast_corner(self, which='ast_sampler', **kwargs):
        '''plot_corner for the ast_sampler chain; see plot_corner for kwargs'''
        return self.plot_corner(which=which, **kwargs)

    def plot_rv_corner(self, which='rv_sampler', **kwargs):
        '''plot_corner for the rv_sampler chain; see plot_corner for kwargs'''
        return self.plot_corner(which=which, **kwargs)

    def plot_ast_rv_corner(self, which='ast_rv_sampler', **kwargs):

        '''
        truths, if given, is a dict of {column_name: true_value} -- not every
        plotted column needs an entry, corner.corner skips the truth marker
        for any column left out

        omega is the free RV parameter; omega_ast is the value implied by the
        TI elements (A, B, F, G) -- they're tied mod pi, not identical, so
        both are worth plotting together as a consistency check

        a1_m_a0 (a1-a0, in AU) is not in the default params -- pass it
        explicitly if wanted. It's a joint constraint on the flux ratio and
        M1, not the flux ratio alone (see _get_ast_rv_mcmc_chain), and only
        equals a_rel*eps/(1+eps) when the companion's mass fraction exceeds
        its light fraction
        '''

        return self.plot_corner(which=which, **kwargs)

    def plot_K1_comparison(self, which_pred='ast_sampler', which_meas='rv_sampler',
                           ax=None, savefig=None, nbins=50, colors=None,
                           legend_kwargs=None):

        '''
        Overlay the posterior of K1_pred (the K1 implied by the astrometric
        orbit for a dark companion, a0=a1) with the K1 measured from the RVs.
        For a dark companion the two agree; a measured K1 above the prediction
        means a1 > a0, i.e. the companion contributes light (or the
        astrometric a0/incl is off)

        which_pred: chain supplying K1_pred -- 'ast_sampler' (astrometry only)
                    or 'ast_rv_sampler' (joint)
        which_meas: chain supplying K1 -- 'rv_sampler' (RVs only) or
                    'ast_rv_sampler' (joint)

        The defaults compare the two fully independent fits, which share no
        data. Passing 'ast_rv_sampler' to both is a consistency check within
        the joint chain

        legend_kwargs is passed through to ax.legend (e.g. loc, fontsize)
        on top of the defaults
        '''

        pred_samples, _ = self.get_mcmc_chain(which=which_pred)
        meas_samples, _ = self.get_mcmc_chain(which=which_meas)

        if 'K1_pred' not in pred_samples.columns:
            raise ValueError(f'{which_pred} chain has no K1_pred column')
        if 'K1' not in meas_samples.columns:
            raise ValueError(f'{which_meas} chain has no K1 column')

        K1_pred = pred_samples.K1_pred.values
        K1_meas = meas_samples.K1.values

        if colors is None:
            colors = plotutils.overlay_colors[:2]

        fig, ax, created_fig = plotutils.fig_init(ax=ax, figsize=(8, 6))

        bins = np.linspace(min(K1_pred.min(), K1_meas.min()),
                           max(K1_pred.max(), K1_meas.max()), nbins+1)

        for vals, color, name in zip(
                [K1_pred, K1_meas], colors,
                [r'K_{1,\rm{pred}}', r'K_1']):

            lo, med, hi = np.percentile(vals, [16, 50, 84])
            #plotutils.round_val_err_uneven returns a $...$ string; strip the
            #delimiters so the whole label is one math-mode expression
            val_string = plotutils.round_val_err_uneven(med, med-lo, hi-med).strip('$')
            label = r'$' + name + '=' + val_string + r'\ \rm{km/s}$'

            ax.hist(vals, bins=bins, density=True, histtype='step',
                    color=color, lw=2, label=label)
            ax.hist(vals, bins=bins, density=True, histtype='stepfilled',
                    color=color, alpha=0.2)
            #ax.axvline(med, color=color, ls='--', lw=1)

        ax.set_xlabel(r'$K_1\ \rm{[km/s]}$', fontsize=25)
        ax.set_ylabel(r'$\rm{Posterior\ density}$', fontsize=25)

        legend_defaults = dict(fontsize=16, edgecolor='black')
        if legend_kwargs is not None:
            legend_defaults.update(legend_kwargs)
        ax.legend(**legend_defaults)

        return plotutils.plt_return(created_fig, fig, ax, savefig)

    def plot_rv_orbit(self, ax=None, savefig=None, which='rv_sampler',
                      legend=False, tmin=None, tmax=None, nsamples=100,
                      which_pred=None, model_color='xkcd:red',
                      pred_color='xkcd:azure', data_color='black',
                      legend_kwargs=None):

        '''
        Plot the single-lined RV model with the observed RVs, colored by
        instrument. Each RV has the median offset of its offset_group
        (from the which chain) subtracted, so all instruments are shown on
        the reference instrument's velocity scale

        which_pred, if given ('ast_sampler' or 'ast_rv_sampler'), overlays
        the RV curve predicted by that chain's astrometric orbit for a dark
        companion: K1_pred in place of K1 (see _get_ast_mcmc_chain), with
        P, ecc, phi_p, and omega from the same sample. gamma is the sample's
        fitted value if the chain has one (ast_rv_sampler) and 0 otherwise
        (ast_sampler), so the astrometry-only prediction is centered on zero
        rather than on the data

        Astrometry alone only fixes omega mod pi, and the wrong branch
        mirrors the RV curve, so each predicted sample's omega is put on the
        branch nearest the median omega of the fitted chain (which). That
        uses the RVs to break a binary degeneracy, not to set the amplitude

        model_color and pred_color set the fitted and predicted curve
        families. data_color is either one color for all RV points or a dict
        {instrument: color}; instruments missing from the dict are drawn black

        legend_kwargs is passed through to ax.legend (e.g. loc, fontsize)
        on top of the defaults when legend=True
        '''

        fig, ax, created_fig = plotutils.fig_init(ax=ax, figsize=(10, 6))

        rv_samples, lnprob = self.get_mcmc_chain(which=which)

        if tmin is None:
            tmin = self.df_rv.JD.min() - 0.1*rv_samples.period.median()
        if tmax is None:
            tmax = self.df_rv.JD.max() + 0.1*rv_samples.period.median()
        t_grid = np.linspace(tmin, tmax, int(1e4))

        for i in range(nsamples):
            sample = rv_samples.iloc[np.random.randint(len(rv_samples))]
            model = mcmc_functions.rv_model(
                    t_grid, sample.K1, sample.gamma, sample.phi_p,
                    sample.x, sample.y, sample.period)
            ax.plot(t_grid, model, color=model_color, lw=1, alpha=0.2, zorder=1)

        if which_pred is not None:

            pred_samples, _ = self.get_mcmc_chain(which=which_pred)
            if 'K1_pred' not in pred_samples.columns:
                raise ValueError(f'{which_pred} chain has no K1_pred column')

            omega_ref = rv_samples.omega.median()

            for i in range(nsamples):
                sample = pred_samples.iloc[np.random.randint(len(pred_samples))]

                #resolve the omega mod pi ambiguity toward the fitted chain
                omega = sample.omega
                if abs(mcmc_functions._wrapped_angle_diff(
                        omega, omega_ref, 2*np.pi)) > np.pi/2:
                    omega += np.pi

                x = np.sqrt(sample.ecc)*np.cos(omega)
                y = np.sqrt(sample.ecc)*np.sin(omega)
                gamma = sample.gamma if 'gamma' in pred_samples.columns else 0.0

                model = mcmc_functions.rv_model(
                        t_grid, sample.K1_pred, gamma, sample.phi_p,
                        x, y, sample.period)
                ax.plot(t_grid, model, color=pred_color, lw=1, alpha=0.2, zorder=1)

        #Median offset per offset_group, zero for the reference instrument
        rv_offsets = [0.0]
        for col in self._rv_offset_cols():
            rv_offsets.append(rv_samples[col].median())
        rv_offsets = np.array(rv_offsets)

        data_handles = []
        for instrument, df_instrument in self.df_rv.groupby('Instrument'):
            if isinstance(data_color, dict):
                color = data_color.get(instrument, 'black')
            else:
                color = data_color
            rv_corrected = ( df_instrument.RV1.values -
                             rv_offsets[df_instrument.offset_group.values] )
            eb = ax.errorbar(df_instrument.JD, rv_corrected,
                             yerr=df_instrument.RV1_err,
                             marker='o', color=color, ls='',
                             alpha=0.8,
                             label=instrument, zorder=2)
            data_handles.append(eb)

        ax.set_xlim(tmin, tmax)
        ax.set_xlabel(r'$\rm{JD} - ' + f'{DR4_REF_JD:.3f}' + r'\ \rm{[d]}$', fontsize=25)
        ax.set_ylabel(r'$\rm{RV}\ \rm{[km/s]}$', fontsize=25)

        if legend:
            #proxy handles so the legend lines are drawn at full opacity,
            #while the plotted posterior draws stay translucent
            fit_label = 'RV+Ast model' if which == 'ast_rv_sampler' else 'RV model'
            handles = [ Line2D([], [], color=model_color, lw=2, label=fit_label) ]
            if which_pred is not None:
                handles.append(Line2D([], [], color=pred_color, lw=2,
                                      label='Predicted RV model\n' + r'$(\epsilon=0)$'))
            handles += data_handles

            legend_defaults = dict(edgecolor='black', fontsize=15)
            if legend_kwargs is not None:
                legend_defaults.update(legend_kwargs)
            ax.legend(handles=handles, **legend_defaults)

        return plotutils.plt_return(created_fig, fig, ax, savefig)

    def plot_flux_ratio(self, which='ast_rv_sampler', ax=None, savefig=None,
                        nbins=50, color=None, xlim=None, legend_kwargs=None):

        '''
        Posterior of the flux ratio eps=F2/F1 from the joint chain, for the
        primary mass set with set_M1 (see _get_ast_rv_mcmc_chain for the
        derivation). eps=0 is a dark companion; eps<0 is unphysical and means
        the RV a1 falls short of the astrometric a0 (K1 < K1_pred) -- those
        samples are kept, since a posterior piling up there is the signal
        that something is off

        xlim, if given, restricts the histogram range (the tail of eps can
        be long when K1_pred is poorly constrained)

        legend_kwargs is passed through to ax.legend (e.g. loc, fontsize)
        on top of the defaults
        '''

        if self._M1 is None:
            raise ValueError('M1 not set -- call set_M1(value, err) first')

        samples, _ = self.get_mcmc_chain(which=which)
        if 'eps' not in samples.columns:
            raise ValueError(f'{which} chain has no eps column')

        eps = samples.eps.values

        if color is None:
            color = plotutils.overlay_colors[0]

        fig, ax, created_fig = plotutils.fig_init(ax=ax, figsize=(8, 6))

        if xlim is None:
            bins = np.linspace(eps.min(), eps.max(), nbins+1)
        else:
            bins = np.linspace(xlim[0], xlim[1], nbins+1)

        lo, med, hi = np.percentile(eps, [16, 50, 84])

        #plotutils.round_val_err_uneven returns a $...$ string; strip the delimiters
        #so the label is one math-mode expression
        val_string = plotutils.round_val_err_uneven(med, med-lo, hi-med).strip('$')
        label = r'$\epsilon=' + val_string + r'$'

        ax.hist(eps, bins=bins, density=True, histtype='step',
                color=color, lw=2, label=label)
        ax.hist(eps, bins=bins, density=True, histtype='stepfilled',
                color=color, alpha=0.2)
        #ax.axvline(med, color=color, ls='--', lw=1)
        #ax.axvline(0, color='black', ls=':', lw=1.5)

        if xlim is not None:
            ax.set_xlim(xlim)

        ax.set_xlabel(r'$\epsilon = F_2/F_1$', fontsize=25)
        ax.set_ylabel(r'$\rm{Posterior\ density}$', fontsize=25)

        legend_defaults = dict(fontsize=16, edgecolor='black')
        if legend_kwargs is not None:
            legend_defaults.update(legend_kwargs)
        ax.legend(**legend_defaults)

        return plotutils.plt_return(created_fig, fig, ax, savefig)

    def compare_mcmc_corner(self, which_list, params=None, model_labels=None,
                            colors=None, figsize=None, title_spacing=0.16,
                            savefig=None, return_fig_ax=False):

        '''
        Overlay the posterior corner plots of several samplers (e.g.
        ['ast_sampler', 'rv_sampler', 'ast_rv_sampler']) on a shared grid, to
        check that the individual and joint fits agree

        params defaults to the intersection of the requested chains' columns
        (only what every requested sampler actually constrains), unlike
        plot_ast_corner/plot_rv_corner/plot_ast_rv_corner's fixed defaults --
        pass params explicitly for anything broader; any chain missing a
        requested column is silently skipped in that panel rather than raising

        note: the 'omega' column means different things in different chains
        -- the TI-implied value in ast_sampler, the free RV parameter in
        rv_sampler and ast_rv_sampler (see mcmc_functions.lnprior_ast_rv) --
        so overlaying it across sampler types is a real comparison, but not
        of literally the same estimator
        '''

        samples_list = [ self.get_mcmc_chain(which=w)[0].copy() for w in which_list ]

        if params is None:
            common_cols = set(samples_list[0].columns)
            for s in samples_list[1:]:
                common_cols &= set(s.columns)
            params = [ c for c in samples_list[0].columns if c in common_cols ]


        labels_dict = dict(CORNER_LABELS)
        units_dict = dict(CORNER_UNITS)

        #RV offset labels depend on the instruments, as in plot_corner
        if hasattr(self, 'offset_instruments'):
            for instrument in self.offset_instruments[1:]:
                label = instrument.replace('_', r'\_')
                labels_dict[f'rv_offset_{instrument}'] = r'$\delta\rm{RV}_{\rm{'+label+r'}}\ \rm{[km/s]}$'
                units_dict[f'rv_offset_{instrument}'] = r'$\rm{[km/s]}$'

        labels = [ labels_dict.get(c, c) for c in params ]
        units = [ units_dict.get(c, '') for c in params ]

        samples_list = [ s[[c for c in params if c in s.columns]]
                         for s in samples_list ]

        if model_labels is None:
            model_labels = which_list

        return plotutils.overlay_corner(
                samples_list, params, labels, units,
                model_labels=model_labels, colors=colors, figsize=figsize,
                title_spacing=title_spacing, savefig=savefig,
                return_fig_ax=return_fig_ax)
