#!/usr/bin/env python

from astropy.coordinates import get_body_barycentric
from astropy.table import Table
from astropy.time import Time
from astropy import units as u
import arviz as az
import corner
import emcee
import inspect
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib import rc
rc('text', usetex=True)
import numpy as np
import pandas as pd
import pickle

from . import gaia_data
from . import imaging_fitter
from . import mcmc_functions
from . import plotutils
from . import utils
from .utils import gaiamock, c_funcs

#Dom Rowan 2026

DR4_REF_JD = 2457936.875   # gaiamock.rescale_times_astrometry, data_release='dr4'
AU_PER_DAY_KMS = (1*u.AU/u.day).to('km/s').value   # 1731.46 km/s

#The 12-parameter Thiele-Innes vector as gaiamock takes it, period in days.
#self.p0 and the theta_array passed to gaiamock use this order
ti_cols = ['ra_off', 'dec_off', 'plx', 'pmra', 'pmdec',
           'period', 'ecc', 'phi_p', 'A', 'B', 'F', 'G']

#Sampled (theta) columns. Every sampler fits lnP = ln(period/day) with a
#flat prior, i.e. log-uniform in period (see mcmc_functions); the chain
#getters add a period column in days
mcmc_cols = ['ra_off', 'dec_off', 'plx', 'pmra', 'pmdec',
             'lnP', 'ecc', 'phi_p', 'A', 'B', 'F', 'G']

mcmc_cols_sb1 = ['K1', 'gamma', 'phi_p', 'x', 'y', 'lnP']

mcmc_cols_ast_sb1 = mcmc_cols + ['K1', 'gamma', 'omega']

mcmc_cols_sb2 = ['K1', 'K2', 'gamma', 'phi_p', 'x', 'y', 'lnP']

mcmc_cols_ast_sb2 = mcmc_cols + ['K1', 'K2', 'gamma', 'omega']

#RV + Gaia astrometry + imaging separation (imaging_fitter), with or without
#the HGCA proper motions. The linear astrometric terms are not sampled
mcmc_cols_ast_sb1_sep = ['K1', 'gamma', 'phi_p', 'x', 'y', 'lnP', 'a_mas', 'cosi',
                         'dist', 'Omega', 'flux_ratio', 'ln_sigma_ast']

#Index of phi_p in theta for each sampler; the chains are wrapped on it
phi_p_index = {'ast_sampler': 7, 'sb1_sampler': 2, 'ast_sb1_sampler': 7,
               'sb2_sampler': 3, 'ast_sb2_sampler': 7,
               'ast_sb1_sep_sampler': 2, 'ast_sb1_sep_hgca_sampler': 2}

#M sin^3(i) in Msun from P in days and K in km/s: 1 day * (1 km/s)^3 / (2*pi*G),
#the same constant as the spectroscopic mass function
MSINI_CONST = 1.0361e-7

#Axis labels and unit strings for every chain column, shared by the corner
#plot methods. Columns missing here fall back to the raw column name
CORNER_LABELS = {
        'ra_off': r'$\Delta\alpha^*\ \rm{[mas]}$',
        'dec_off': r'$\Delta\delta\ \rm{[mas]}$',
        'plx': r'$\varpi\ \rm{[mas]}$',
        'plx_corr': r'$\varpi_{\rm{corr}}\ \rm{[mas]}$',
        'pmra': r'$\mu_{\alpha^*}\ \rm{[mas/yr]}$',
        'pmdec': r'$\mu_{\delta}\ \rm{[mas/yr]}$',
        'period': r'$P\ \rm{[d]}$',
        'lnP': r'$\ln(P/\rm{d})$',
        'ecc': r'$e$',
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
        'a1_m_a0': r'$a_1-a_0\ \rm{[AU]}$',
        'K2': r'$K_2\ \rm{[km/s]}$',
        'M1_sin3i': r'$M_1\sin^3 i\ \rm{[M_\odot]}$',
        'M2_sin3i': r'$M_2\sin^3 i\ \rm{[M_\odot]}$',
        'a_rel': r'$a_{\rm{rel}}\ \rm{[AU]}$',
        'eps_alt': r'$\epsilon_{\rm{alt}}=F_2/F_1$',
        'jitter1': r'$s_1\ \rm{[km/s]}$',
        'jitter2': r'$s_2\ \rm{[km/s]}$',
        'a_mas': r'$a\ \rm{[mas]}$',
        'a_au': r'$a\ \rm{[AU]}$',
        'cosi': r'$\cos i$',
        'dist': r'$d\ \rm{[pc]}$',
        'flux_ratio': r'$F_2/F_1\ (G)$',
        'sigma_ast': r'$\sigma_{\rm{ast}}\ \rm{[mas]}$',
        'mtot': r'$M_{\rm{tot}}\ \rm{[M_\odot]}$'}

CORNER_UNITS = {
        'ra_off': r'$\rm{[mas]}$',
        'dec_off': r'$\rm{[mas]}$',
        'plx': r'$\rm{[mas]}$',
        'plx_corr': r'$\rm{[mas]}$',
        'pmra': r'$\rm{[mas/yr]}$',
        'pmdec': r'$\rm{[mas/yr]}$',
        'period': r'$[\rm{d}]$',
        'lnP': '',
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
        'a1_m_a0': r'$\rm{[AU]}$',
        'K2': r'$\rm{[km/s]}$',
        'M1_sin3i': r'$\rm{[M_\odot]}$',
        'M2_sin3i': r'$\rm{[M_\odot]}$',
        'a_rel': r'$\rm{[AU]}$',
        'eps_alt': '',
        'jitter1': r'$\rm{[km/s]}$',
        'jitter2': r'$\rm{[km/s]}$',
        'a_mas': r'$\rm{[mas]}$',
        'a_au': r'$\rm{[AU]}$',
        'cosi': '',
        'dist': r'$\rm{[pc]}$',
        'flux_ratio': '',
        'sigma_ast': r'$\rm{[mas]}$',
        'mtot': r'$\rm{[M_\odot]}$'}

#Per-sampler label overrides: the joint chain carries both fM/fM_rv and
#omega/omega_ast, so its generic labels are qualified to tell them apart
CORNER_LABEL_OVERRIDES = {
        'ast_sb1_sampler': {
                'fM': r'$f(M)_{ast}\ \rm{[M_\odot]}$',
                'omega': r'$\omega_{RV}\ \rm{[rad]}$',
                'omega_deg': r'$\omega_{RV}\ \rm{[deg]}$'},
        'ast_sb2_sampler': {
                'fM': r'$f(M)_{ast}\ \rm{[M_\odot]}$',
                'omega': r'$\omega_{RV}\ \rm{[rad]}$',
                'omega_deg': r'$\omega_{RV}\ \rm{[deg]}$'}}

#Default columns for plot_corner, per sampler
DEFAULT_CORNER_PARAMS = {
        'ast_sampler': ['plx', 'pmra', 'pmdec', 'period', 'ecc', 'Tp',
                        'a0', 'Omega', 'omega', 'incl'],
        'sb1_sampler': ['K1', 'gamma', 'T0', 'ecc', 'omega', 'period'],
        'ast_sb1_sampler': ['plx', 'period', 'ecc', 'Tp', 'a0', 'incl',
                           'K1', 'gamma', 'omega', 'omega_ast'],
        'sb2_sampler': ['K1', 'K2', 'gamma', 'T0', 'ecc', 'omega', 'period'],
        'ast_sb2_sampler': ['plx', 'period', 'ecc', 'Tp', 'a0', 'incl',
                            'K1', 'K2', 'gamma', 'omega', 'omega_ast'],
        'ast_sb1_sep_sampler': ['K1', 'gamma', 'period', 'ecc', 'omega_deg', 'a_mas',
                                'incl_deg', 'Omega_deg', 'dist', 'flux_ratio',
                                'sigma_ast', 'M1', 'M2'],
        'ast_sb1_sep_hgca_sampler': ['K1', 'gamma', 'period', 'ecc', 'omega_deg', 'a_mas',
                                     'incl_deg', 'Omega_deg', 'dist', 'flux_ratio',
                                     'sigma_ast', 'M1', 'M2']}

class AstrometricBinary:

    def __init__(self, source=None):

        self._burnin = {}
        #whether each sampler was run with fit_jitter, read when building its chain
        self._fit_jitter = {}
        self._lnprob_cutoff = {}
        #(samples, lnprob) of chains read with load_mcmc_chain, keyed by sampler name
        self._loaded_chains = {}
        #Prior period range and outlier rejection, as get_initial_solution sets
        #them; defaults here so a loaded chain can start a joint fit
        self._period_bounds = (100, 1e4)
        self._reject_outlier = True

        #Primary mass estimate (Msun) and its 1-sigma uncertainty, set with
        #set_M1. Needed for the flux ratio eps=F2/F1 (see set_M1); not used
        #by any of the fits themselves
        self._M1 = None
        self._M1_err = None

        #Parallax zero point (mas) and its 1-sigma uncertainty, set with
        #set_parallax_bias. Only enters the derived quantities through
        #plx_corr = plx - bias; not used by any of the fits themselves
        self._plx_bias = None
        self._plx_bias_err = None

        if source is not None:
            self.source = source

    def load_ast_direct(self, t_ast_yr, psi, plx_factor, ast_obs, ast_err, ra0=None, dec0=None):

        '''
        Load epoch astrometry from arrays. ra0, dec0 are the source position
        in degrees, needed only for plot_ast_trajectory
        '''

        self.t_ast_yr = t_ast_yr
        self.psi = psi
        self.plx_factor = plx_factor
        self.ast_obs = ast_obs
        self.ast_err = ast_err

        self.ra0 = ra0
        self.dec0 = dec0

    def load_ast(self, path):

        '''
        Load DR4 epoch astrometry from a VOTable path, or from the DataFrame
        gaia_data.load / gaia_data.download gives
        '''

        if isinstance(path, pd.core.frame.DataFrame):
            self.df_ast = path.copy()
        else:
            self.df_ast = gaia_data.load(path)

        self.source = self.df_ast.source_id.iloc[0]
        self.ra0 = self.df_ast.ra0.iloc[0]
        self.dec0 = self.df_ast.dec0.iloc[0]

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

    def load_gaia(self, source_id, save_dir=None, rvs=True):

        '''
        Download the DR4 epoch astrometry of source_id and load it, along
        with the epoch RVS RVs if the source has any and rvs=True

        save_dir is passed to gaia_data.download: the VOTables are kept
        there and read back on later calls instead of downloaded again

        To fit RVS together with other RVs, concatenate
        gaia_data.load_rvs(path) with the other table and call load_rv
        '''

        df_ast, df_rv = gaia_data.download(source_id, save_dir=save_dir)
        self.load_ast(df_ast)

        if rvs and df_rv is not None:
            self.load_rv(df_rv)
            print(f"RVS RVs            : {len(self.df_rv)}")

    def load_rv(self, path, subtract_ref=True, offset_groups=None):

        '''
        Read a single-lined RV table (JD, RV1, RV1_err, Instrument columns,
        matching binaryspectra's df_rv) into self.df_rv

        JD is shifted to days since DR4_REF_JD, not a free time_offset --
        run_ast_sb1_mcmc shares phi_p between the ast and RV halves of theta,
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

        For a double-lined binary, add RV2 and RV2_err columns (the
        secondary's RVs) for run_sb2_mcmc/run_ast_sb2_mcmc. Either RV1 or
        RV2 may be NaN at an epoch where that component wasn't measured.
        The SB1 fits only use RV1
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

    def load_sep(self, jd, sep, sep_err):

        '''
        Load projected angular separations from imaging for
        run_ast_sb1_sep_mcmc: epochs in JD, separations and errors in mas.
        One or several epochs. The epochs are stored in days since
        DR4_REF_JD, like the RV times
        '''

        self.t_sep = np.atleast_1d(np.asarray(jd, dtype=float)) - DR4_REF_JD
        self.sep = np.atleast_1d(np.asarray(sep, dtype=float))
        self.sep_err = np.atleast_1d(np.asarray(sep_err, dtype=float))

    def load_hgca(self, path, hip_id):

        '''
        Load the star's row of the Hipparcos-Gaia Catalog of Accelerations
        (EDR3 version, Brandt 2021) from the FITS file at path, for
        run_ast_sb1_sep_mcmc(use_hgca=True)
        '''

        hgca_table = Table.read(path)
        rows = hgca_table[hgca_table['hip_id'] == hip_id]
        if len(rows) != 1:
            raise ValueError(f'{len(rows)} HGCA rows with hip_id {hip_id}')

        self.hgca_row = rows[0]
        self.hgca = imaging_fitter.hgca_data(self.hgca_row)

    def _rv_offset_cols(self):

        #Chain column names for the RV offsets, in theta order
        return [ f'rv_offset_{instrument}' for instrument in self.offset_instruments[1:] ]

    def is_sb2(self):
        '''True if the loaded RV table has secondary RVs (RV2, RV2_err columns)'''
        return ( hasattr(self, 'df_rv') and
                 'RV2' in self.df_rv.columns and 'RV2_err' in self.df_rv.columns )

    def _sb2_data(self):

        '''
        Argument tuple for mcmc_functions.lnlike_sb2:
        (t, rv1, rv1_err, rv2, rv2_err, offset_group, mask1, mask2). The masks
        are built once here so the likelihood doesn't redo np.isfinite each call
        '''

        if not self.is_sb2():
            raise ValueError('SB2 fits need RV2 and RV2_err columns in df_rv')

        rv1 = self.df_rv.RV1.values.astype(float)
        rv2 = self.df_rv.RV2.values.astype(float)
        rv1_err = self.df_rv.RV1_err.values.astype(float)
        rv2_err = self.df_rv.RV2_err.values.astype(float)

        mask1 = np.isfinite(rv1) & np.isfinite(rv1_err)
        mask2 = np.isfinite(rv2) & np.isfinite(rv2_err)

        return (self.df_rv.JD.values.astype(float), rv1, rv1_err, rv2, rv2_err,
                self.df_rv.offset_group.values.astype(np.int64), mask1, mask2)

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

    @staticmethod
    def _init_walkers(p0, scale, nwalkers, lnprior, prior_args, lnprob, lnprob_args,
                      max_tries=1000, rng=np.random):

        '''
        Start nwalkers in a Gaussian ball of width scale around p0, redrawing
        any walker whose posterior (prior and likelihood) is not finite

        Raises ValueError if p0 itself has a non-finite prior or likelihood,
        since no amount of redrawing around it is guaranteed to help, and
        RuntimeError if a walker is still bad after max_tries redraws

        rng is the generator for the draws: np.random (the global state, the
        default) or a seeded np.random.Generator
        '''

        lp0 = lnprior(p0, *prior_args)
        if not np.isfinite(lp0):
            raise ValueError(
                f"The starting point p0 is outside the prior (lnprior = {lp0}). "
                "Common causes: an eccentricity at or above ecc_max, a period "
                "outside [period_min, period_max], a non-positive K or "
                "parallax, or, for the joint fits, an "
                "omega guess more than omega_tol from the astrometric omega "
                f"mod pi. p0 = {p0}")
        if not np.isfinite(lnprob(p0, *lnprob_args)):
            raise ValueError(
                "The starting point p0 is inside the prior but its likelihood "
                f"is not finite. p0 = {p0}")

        ndim = len(p0)
        pos = p0 + scale*rng.standard_normal((nwalkers, ndim))
        for i in range(nwalkers):
            for _ in range(max_tries):
                if np.isfinite(lnprob(pos[i], *lnprob_args)):
                    break
                pos[i] = p0 + scale*rng.standard_normal(ndim)
            else:
                raise RuntimeError(
                    f"Walker {i} still has a non-finite posterior after "
                    f"{max_tries} redraws around p0; p0 is probably on a prior "
                    "boundary in several parameters at once. Try a smaller "
                    "pos_scatter or move p0 off the boundary")

        return pos

    def run_ast_mcmc(self, niters=5000, nwalkers=48, pos_scatter=1e-3, lnP_scatter=None, progress=True, seed=None,
                     **lnprob_kwargs):

        '''
        MCMC sampling of the 12-parameter Thiele-Innes model with emcee,
        starting the walkers in a ball around the nonlinear solution p0
        '''

        if not hasattr(self, 'p0'):
            self.get_initial_solution()

        lnprob_kwargs.setdefault('period_min', float(self._period_bounds[0]))
        lnprob_kwargs.setdefault('period_max', float(self._period_bounds[1]))
        lnprob_kwargs.setdefault('reject_outlier', self._reject_outlier)

        ast_data = mcmc_functions.package_ast_data(
                self.t_ast_yr, self.psi, self.plx_factor,
                self.ast_obs, self.ast_err)

        #theta samples lnP in place of the period
        p0 = self.p0.copy()
        p0[5] = np.log(p0[5])

        #emcee gets every argument positionally: calling a numba function
        #with keywords from Python costs ~30 us per call. Binding to the
        #signature fills in defaults and rejects misspelled keys, and the
        #redraw below uses the same prior arguments as the sampler
        bound = inspect.signature(mcmc_functions.lnprob_ast.py_func).bind(
                p0, ast_data, **lnprob_kwargs)
        bound.apply_defaults()
        lnprob_args = tuple(bound.arguments.values())[1:]
        prior_args = tuple(bound.arguments[k] for k in list(inspect.signature(
                mcmc_functions.lnprior_ast.py_func).parameters)[1:])

        ndim = len(p0)
        scale = pos_scatter*np.maximum(np.abs(p0), 1e-2)
        #a pos_scatter spread in lnP is a fractional pos_scatter spread in P
        scale[5] = pos_scatter if lnP_scatter is None else lnP_scatter
        #seed=None draws from the global state (np.random.seed still works);
        #a seed fixes both the walker starts and emcee's moves
        rng = np.random if seed is None else np.random.default_rng(seed)
        pos = self._init_walkers(p0, scale, nwalkers,
                mcmc_functions.lnprior_ast, prior_args,
                mcmc_functions.lnprob_ast, lnprob_args, rng=rng)

        self._loaded_chains.pop('ast_sampler', None)
        self.ast_sampler = emcee.EnsembleSampler(
                nwalkers, ndim, mcmc_functions.lnprob_ast,
                args=lnprob_args)

        if seed is not None:
            self.ast_sampler.random_state = np.random.RandomState(seed).get_state()
        self.ast_sampler.run_mcmc(pos, niters, progress=progress)

    def run_sb1_mcmc(self, guess, niters=5000, nwalkers=48, pos_scatter=1e-3, fit_jitter=False, lnP_scatter=None, progress=True, seed=None,
                    **lnprob_kwargs):

        '''
        MCMC sampling of the single-lined RV orbit with emcee, starting the
        walkers in a ball around guess = (K1, gamma, phi_p, ecc, omega, period)

        One RV offset per instrument in self.offset_instruments[1:] is
        appended to theta, starting at zero. gamma is the reference
        instrument's systemic velocity. Offset walkers start with a 0.2 km/s spread

        fit_jitter=True appends ln(jitter) to the end of theta. Its prior knee
        jitter_sigma0 is the median RV1_err; its walkers start at no jitter
        (0.01 km/s), and jitter_max (5 km/s unless given in lnprob_kwargs)
        caps it.
        The other RV fits work the same way, with one jitter per star for SB2
        '''

        K1, gamma, phi_p, ecc, omega, period = guess
        x = np.sqrt(ecc)*np.cos(omega)
        y = np.sqrt(ecc)*np.sin(omega)

        n_offsets = len(self.offset_instruments) - 1
        p0 = np.concatenate([[K1, gamma, phi_p, x, y, np.log(period)], np.zeros(n_offsets)])

        lnprob_kwargs['fit_jitter'] = fit_jitter
        if fit_jitter:
            lnprob_kwargs['jitter_sigma0'] = float(np.median(self.df_rv.RV1_err.values))
            #Start at no jitter (0.01 km/s, since ln(jitter) is sampled)
            p0 = np.append(p0, np.log(np.full(np.size(lnprob_kwargs['jitter_sigma0']), 0.01)))

        lnprob_kwargs.setdefault('period_min', 10.0)
        lnprob_kwargs.setdefault('period_max', 1e4)
        lnprob_kwargs.setdefault('rv_offset_sigma', 1.5)

        rv_data = (self.df_rv.JD.values.astype(float),
                   self.df_rv.RV1.values.astype(float),
                   self.df_rv.RV1_err.values.astype(float),
                   self.df_rv.offset_group.values.astype(np.int64))

        #positional arguments for emcee and the redraw, as in run_ast_mcmc
        bound = inspect.signature(mcmc_functions.lnprob_sb1.py_func).bind(
                p0, *rv_data, **lnprob_kwargs)
        bound.apply_defaults()
        lnprob_args = tuple(bound.arguments.values())[1:]
        prior_args = tuple(bound.arguments[k] for k in list(inspect.signature(
                mcmc_functions.lnprior_sb1.py_func).parameters)[1:])

        ndim = len(p0)
        scale = pos_scatter*np.maximum(np.abs(p0), 1e-2)
        #Offsets start at zero, so give their walkers a fixed 0.2 km/s spread
        #instead of a fraction of p0
        scale[6:] = 0.2
        scale[5] = pos_scatter if lnP_scatter is None else lnP_scatter   #lnP, a fractional spread in P
        if fit_jitter:
            scale[-1] = 0.3
        #seed=None draws from the global state (np.random.seed still works);
        #a seed fixes both the walker starts and emcee's moves
        rng = np.random if seed is None else np.random.default_rng(seed)
        pos = self._init_walkers(p0, scale, nwalkers,
                mcmc_functions.lnprior_sb1, prior_args,
                mcmc_functions.lnprob_sb1, lnprob_args, rng=rng)

        self.sb1_sampler = emcee.EnsembleSampler(
                nwalkers, ndim, mcmc_functions.lnprob_sb1,
                args=lnprob_args)

        self._fit_jitter['sb1_sampler'] = fit_jitter
        self._loaded_chains.pop('sb1_sampler', None)
        if seed is not None:
            self.sb1_sampler.random_state = np.random.RandomState(seed).get_state()
        self.sb1_sampler.run_mcmc(pos, niters, progress=progress)

    def run_ast_sb1_mcmc(self, rv_guess, niters=5000, nwalkers=48, pos_scatter=1e-3, fit_jitter=False, lnP_scatter=None, progress=True, seed=None,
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
        mcmc_functions.lnprior_ast_sb1 for why astrometry alone can't pin
        down omega vs omega+pi

        One RV offset per instrument in self.offset_instruments[1:] is
        appended after omega, starting at zero with a 0.2 km/s walker
        spread, as in run_sb1_mcmc
        '''

        if not hasattr(self, 'p0'):
            self.get_initial_solution()

        K1, gamma, omega = rv_guess
        n_offsets = len(self.offset_instruments) - 1
        p0 = np.concatenate([self.p0, [K1, gamma, omega], np.zeros(n_offsets)])
        p0[5] = np.log(p0[5])   #theta samples lnP in place of the period

        lnprob_kwargs['fit_jitter'] = fit_jitter
        if fit_jitter:
            lnprob_kwargs['jitter_sigma0'] = float(np.median(self.df_rv.RV1_err.values))
            #Start at no jitter (0.01 km/s, since ln(jitter) is sampled)
            p0 = np.append(p0, np.log(np.full(np.size(lnprob_kwargs['jitter_sigma0']), 0.01)))

        lnprob_kwargs.setdefault('period_min', float(self._period_bounds[0]))
        lnprob_kwargs.setdefault('period_max', float(self._period_bounds[1]))
        lnprob_kwargs.setdefault('reject_outlier', self._reject_outlier)
        lnprob_kwargs.setdefault('omega_tol', 0.2)
        lnprob_kwargs.setdefault('rv_offset_sigma', 1.5)

        ast_data = mcmc_functions.package_ast_data(
                self.t_ast_yr, self.psi, self.plx_factor,
                self.ast_obs, self.ast_err)

        rv_data = (self.df_rv.JD.values.astype(float),
                   self.df_rv.RV1.values.astype(float),
                   self.df_rv.RV1_err.values.astype(float),
                   self.df_rv.offset_group.values.astype(np.int64))

        #positional arguments for emcee and the redraw, as in run_ast_mcmc
        bound = inspect.signature(mcmc_functions.lnprob_ast_sb1.py_func).bind(
                p0, ast_data, rv_data, **lnprob_kwargs)
        bound.apply_defaults()
        lnprob_args = tuple(bound.arguments.values())[1:]
        prior_args = tuple(bound.arguments[k] for k in list(inspect.signature(
                mcmc_functions.lnprior_ast_sb1.py_func).parameters)[1:])

        ndim = len(p0)
        scale = pos_scatter*np.maximum(np.abs(p0), 1e-2)
        #Offsets start at zero, so give their walkers a fixed 0.2 km/s spread
        #instead of a fraction of p0
        scale[15:] = 0.2
        scale[5] = pos_scatter if lnP_scatter is None else lnP_scatter   #lnP, a fractional spread in P
        if fit_jitter:
            scale[-1] = 0.3
        #seed=None draws from the global state (np.random.seed still works);
        #a seed fixes both the walker starts and emcee's moves
        rng = np.random if seed is None else np.random.default_rng(seed)
        pos = self._init_walkers(p0, scale, nwalkers,
                mcmc_functions.lnprior_ast_sb1, prior_args,
                mcmc_functions.lnprob_ast_sb1, lnprob_args, rng=rng)

        self.ast_sb1_sampler = emcee.EnsembleSampler(
                nwalkers, ndim, mcmc_functions.lnprob_ast_sb1,
                args=lnprob_args)

        self._fit_jitter['ast_sb1_sampler'] = fit_jitter
        self._loaded_chains.pop('ast_sb1_sampler', None)
        if seed is not None:
            self.ast_sb1_sampler.random_state = np.random.RandomState(seed).get_state()
        self.ast_sb1_sampler.run_mcmc(pos, niters, progress=progress)

    def run_ast_sb1_sep_mcmc(self, init_from='sb1_sampler', niters=5000, nwalkers=48, pos_scatter=1e-3, fit_jitter=False,
                             use_hgca=False, moves=None, pos=None, progress=True, seed=None,
                             **lnprob_kwargs):

        '''
        Joint MCMC sampling of the single-lined RV orbit, the Gaia epoch
        astrometry, and the imaging separation(s) from load_sep, with the
        model in imaging_fitter. use_hgca=True adds the Hipparcos-Gaia
        proper motions from load_hgca. The sampler is stored as
        ast_sb1_sep_sampler, or ast_sb1_sep_hgca_sampler with use_hgca

        Priors are set through lnprob_kwargs, the keyword arguments of
        imaging_fitter.lnprob: e.g. flux_ratio_mu and flux_ratio_sigma for
        a Gaussian on the G-band flux ratio (flat without them),
        distance_mu and distance_sigma, period_min and period_max. Omega
        is bounded to [Omega_min, Omega_min + 2 pi), Omega_min=0 by
        default; pass e.g. Omega_min=-np.pi if the posterior piles up
        against 0 or 2 pi

        The walkers start from an earlier fit on this object, init_from:

        'sb1_sampler' (RVs only): the RV parameters, offsets, and jitter
            start in a ball around that chain's best sample. cosi and Omega
            are drawn uniformly over their prior ranges, and the distance
            starts at the parallax of a linear 5-parameter fit to the
            astrometry
        'ast_sb1_sampler' (RVs + astrometry): as above for the RV
            parameters; cosi, Omega, and the distance start in a ball
            around the values implied by that chain's best sample

        In both cases the parameters neither earlier fit has are drawn
        broadly: a_mas uniform between 0.5 and 2 times the mean measured
        separation, the flux ratio from its prior if one is given and
        uniform on (0, 1) otherwise, and the astrometric jitter around the
        median along-scan error. Walkers outside the prior are redrawn

        pos, an (nwalkers, ndim) array in imaging_fitter's theta order,
        replaces all of this. moves is passed to emcee.EnsembleSampler
        '''

        which = 'ast_sb1_sep_hgca_sampler' if use_hgca else 'ast_sb1_sep_sampler'
        n_offsets = len(self.offset_instruments) - 1

        lnprob_kwargs['fit_jitter'] = fit_jitter
        if fit_jitter:
            lnprob_kwargs['jitter_sigma0'] = float(np.median(self.df_rv.RV1_err.values))

        rv_data = (self.df_rv.JD.values.astype(float),
                   self.df_rv.RV1.values.astype(float),
                   self.df_rv.RV1_err.values.astype(float),
                   self.df_rv.offset_group.values.astype(np.int64))
        sep_data = (self.t_sep, self.sep, self.sep_err)
        ast_data = mcmc_functions.package_ast_data(
                self.t_ast_yr, self.psi, self.plx_factor,
                self.ast_obs, self.ast_err)
        hgca = self.hgca if use_hgca else None

        #positional arguments for emcee, as in run_ast_mcmc
        bound = inspect.signature(imaging_fitter.lnprob.py_func).bind(
                None, rv_data, sep_data, ast_data, hgca, **lnprob_kwargs)
        bound.apply_defaults()
        lnprob_args = tuple(bound.arguments.values())[1:]

        #seed=None draws from the global state (np.random.seed still works);
        #a seed fixes both the walker starts and emcee's moves
        rng = np.random if seed is None else np.random.default_rng(seed)

        if pos is None:

            #Best sample of the earlier fit, and the scatter of the ball around it
            init_samples, init_lnprob = self.get_mcmc_chain(which=init_from)
            best = init_samples.iloc[np.argmax(init_lnprob)]

            rv_center = np.array([best.K1, best.gamma, best.phi_p, best.x, best.y, best.lnP])
            rv_scale = pos_scatter*np.maximum(np.abs(rv_center), 1e-2)
            rv_scale[5] = pos_scatter
            offset_center = np.array([ best[col] for col in self._rv_offset_cols() ])
            ln_jitter_center = best['ln_jitter1'] if 'ln_jitter1' in best.index else np.log(0.01)

            if init_from == 'sb1_sampler':
                #Parallax of a linear 5-parameter fit (ra_off, dec_off, plx, pmra, pmdec)
                X = np.vstack([np.sin(self.psi), np.cos(self.psi), self.plx_factor,
                               self.t_ast_yr*np.sin(self.psi),
                               self.t_ast_yr*np.cos(self.psi)]).T / self.ast_err[:, None]
                p_5par = np.linalg.lstsq(X, self.ast_obs/self.ast_err, rcond=None)[0]
                dist_center = 1000/p_5par[2]
                cosi_center = None
                Omega_center = None
            elif init_from == 'ast_sb1_sampler':
                dist_center = 1000/best.plx
                cosi_center = np.cos(best.incl)
                #gaiamock reports Omega in [0, pi) and shifts omega_ast by pi
                #to compensate; imaging_fitter builds the orbit from the RV omega
                Omega_center = best.Omega
                if np.cos(best.omega - best.omega_ast) < 0:
                    Omega_center += np.pi
            else:
                raise ValueError("init_from must be 'sb1_sampler' or 'ast_sb1_sampler', "
                                 "or pass pos")

            Omega_min = bound.arguments['Omega_min']
            flux_ratio_mu = bound.arguments['flux_ratio_mu']
            flux_ratio_sigma = bound.arguments['flux_ratio_sigma']

            def draw():
                theta = np.empty(imaging_fitter.N_ORBIT + n_offsets + int(fit_jitter))
                theta[:6] = rv_center + rv_scale*rng.standard_normal(6)
                theta[6] = np.mean(self.sep)*rng.uniform(0.5, 2)
                if cosi_center is None:
                    theta[7] = rng.uniform(-1, 1)
                    theta[9] = rng.uniform(Omega_min, Omega_min + 2*np.pi)
                else:
                    theta[7] = cosi_center + 0.01*rng.standard_normal()
                    theta[9] = ( Omega_min + (Omega_center - Omega_min) % (2*np.pi) +
                                 0.01*rng.standard_normal() )
                theta[8] = dist_center*(1 + 0.01*rng.standard_normal())
                if np.isnan(flux_ratio_mu):
                    theta[10] = rng.uniform(0, 1)
                else:
                    theta[10] = np.abs(flux_ratio_mu + flux_ratio_sigma*rng.standard_normal())
                theta[11] = np.log(np.median(self.ast_err)) + 0.2*rng.standard_normal()
                theta[12:12+n_offsets] = offset_center + pos_scatter*rng.standard_normal(n_offsets)
                if fit_jitter:
                    theta[-1] = ln_jitter_center + 0.3*rng.standard_normal()
                return theta

            pos = np.empty((nwalkers, imaging_fitter.N_ORBIT + n_offsets + int(fit_jitter)))
            for i in range(nwalkers):
                for _ in range(10000):
                    pos[i] = draw()
                    if np.isfinite(imaging_fitter.lnprob(pos[i], *lnprob_args)):
                        break
                else:
                    raise RuntimeError(
                        f"Walker {i} still has a non-finite posterior after 10000 "
                        f"draws; the best sample of {init_from} is probably outside "
                        "the prior (period_min/period_max, ecc_max), or the "
                        "separation and RVs cannot be matched inside it")

        pos = np.asarray(pos, dtype=float)
        sampler = emcee.EnsembleSampler(
                pos.shape[0], pos.shape[1], imaging_fitter.lnprob,
                args=lnprob_args, moves=moves)
        setattr(self, which, sampler)

        self._fit_jitter[which] = fit_jitter
        self._loaded_chains.pop(which, None)
        if seed is not None:
            sampler.random_state = np.random.RandomState(seed).get_state()
        sampler.run_mcmc(pos, niters, progress=progress)

    def run_sb2_mcmc(self, guess, niters=5000, nwalkers=48, pos_scatter=1e-3, fit_jitter=False, lnP_scatter=None, progress=True, seed=None,
                     **lnprob_kwargs):

        '''
        MCMC sampling of the double-lined RV orbit with emcee, starting the
        walkers in a ball around guess = (K1, K2, gamma, phi_p, ecc, omega, period)

        Star 2 shares the orbit, gamma, and the instrument offsets with star
        1 and moves with -K2 (see mcmc_functions.lnlike_sb2). Offsets are
        appended to theta as in run_sb1_mcmc
        '''

        sb2_data = self._sb2_data()

        K1, K2, gamma, phi_p, ecc, omega, period = guess
        x = np.sqrt(ecc)*np.cos(omega)
        y = np.sqrt(ecc)*np.sin(omega)

        n_offsets = len(self.offset_instruments) - 1
        p0 = np.concatenate([[K1, K2, gamma, phi_p, x, y, np.log(period)], np.zeros(n_offsets)])

        lnprob_kwargs['fit_jitter'] = fit_jitter
        if fit_jitter:
            _, _, rv1_err, _, rv2_err, _, mask1, mask2 = sb2_data
            lnprob_kwargs['jitter_sigma0'] = (float(np.median(rv1_err[mask1])),
                                              float(np.median(rv2_err[mask2])))
            #Start at no jitter (0.01 km/s, since ln(jitter) is sampled)
            p0 = np.append(p0, np.log(np.full(np.size(lnprob_kwargs['jitter_sigma0']), 0.01)))

        lnprob_kwargs.setdefault('period_min', 10.0)
        lnprob_kwargs.setdefault('period_max', 1e4)
        lnprob_kwargs.setdefault('rv_offset_sigma', 1.5)

        #positional arguments for emcee and the redraw, as in run_ast_mcmc
        bound = inspect.signature(mcmc_functions.lnprob_sb2.py_func).bind(
                p0, *sb2_data, **lnprob_kwargs)
        bound.apply_defaults()
        lnprob_args = tuple(bound.arguments.values())[1:]
        prior_args = tuple(bound.arguments[k] for k in list(inspect.signature(
                mcmc_functions.lnprior_sb2.py_func).parameters)[1:])

        ndim = len(p0)
        scale = pos_scatter*np.maximum(np.abs(p0), 1e-2)
        #Offsets start at zero, so give their walkers a fixed 0.2 km/s spread
        scale[7:] = 0.2
        scale[6] = pos_scatter if lnP_scatter is None else lnP_scatter   #lnP, a fractional spread in P
        if fit_jitter:
            scale[-2:] = 0.3
        #seed=None draws from the global state (np.random.seed still works);
        #a seed fixes both the walker starts and emcee's moves
        rng = np.random if seed is None else np.random.default_rng(seed)
        pos = self._init_walkers(p0, scale, nwalkers,
                mcmc_functions.lnprior_sb2, prior_args,
                mcmc_functions.lnprob_sb2, lnprob_args, rng=rng)

        self.sb2_sampler = emcee.EnsembleSampler(
                nwalkers, ndim, mcmc_functions.lnprob_sb2,
                args=lnprob_args)

        self._fit_jitter['sb2_sampler'] = fit_jitter
        self._loaded_chains.pop('sb2_sampler', None)
        if seed is not None:
            self.sb2_sampler.random_state = np.random.RandomState(seed).get_state()
        self.sb2_sampler.run_mcmc(pos, niters, progress=progress)

    def run_ast_sb2_mcmc(self, rv_guess, niters=5000, nwalkers=48, pos_scatter=1e-3, fit_jitter=False, lnP_scatter=None, progress=True, seed=None,
                         **lnprob_kwargs):

        '''
        Joint MCMC sampling of the astrometric 12-parameter Thiele-Innes
        model and the double-lined RV orbit, as run_ast_sb1_mcmc but with
        rv_guess = (K1, K2, gamma, omega). period, ecc, and phi_p are shared
        with the astrometric solution, and omega is tied to the TI-implied
        value mod pi (omega_tol)

        With K2 the chain gives dynamical masses and the flux ratio without
        set_M1 -- see _get_ast_sb2_mcmc_chain
        '''

        if not hasattr(self, 'p0'):
            self.get_initial_solution()

        sb2_data = self._sb2_data()

        K1, K2, gamma, omega = rv_guess
        n_offsets = len(self.offset_instruments) - 1
        p0 = np.concatenate([self.p0, [K1, K2, gamma, omega], np.zeros(n_offsets)])
        p0[5] = np.log(p0[5])   #theta samples lnP in place of the period

        lnprob_kwargs['fit_jitter'] = fit_jitter
        if fit_jitter:
            _, _, rv1_err, _, rv2_err, _, mask1, mask2 = sb2_data
            lnprob_kwargs['jitter_sigma0'] = (float(np.median(rv1_err[mask1])),
                                              float(np.median(rv2_err[mask2])))
            #Start at no jitter (0.01 km/s, since ln(jitter) is sampled)
            p0 = np.append(p0, np.log(np.full(np.size(lnprob_kwargs['jitter_sigma0']), 0.01)))

        lnprob_kwargs.setdefault('period_min', float(self._period_bounds[0]))
        lnprob_kwargs.setdefault('period_max', float(self._period_bounds[1]))
        lnprob_kwargs.setdefault('reject_outlier', self._reject_outlier)
        lnprob_kwargs.setdefault('omega_tol', 0.2)
        lnprob_kwargs.setdefault('rv_offset_sigma', 1.5)

        ast_data = mcmc_functions.package_ast_data(
                self.t_ast_yr, self.psi, self.plx_factor,
                self.ast_obs, self.ast_err)

        #positional arguments for emcee and the redraw, as in run_ast_mcmc
        bound = inspect.signature(mcmc_functions.lnprob_ast_sb2.py_func).bind(
                p0, ast_data, sb2_data, **lnprob_kwargs)
        bound.apply_defaults()
        lnprob_args = tuple(bound.arguments.values())[1:]
        prior_args = tuple(bound.arguments[k] for k in list(inspect.signature(
                mcmc_functions.lnprior_ast_sb2.py_func).parameters)[1:])

        ndim = len(p0)
        scale = pos_scatter*np.maximum(np.abs(p0), 1e-2)
        #Offsets start at zero, so give their walkers a fixed 0.2 km/s spread
        scale[16:] = 0.2
        scale[5] = pos_scatter if lnP_scatter is None else lnP_scatter   #lnP, a fractional spread in P
        if fit_jitter:
            scale[-2:] = 0.3
        #seed=None draws from the global state (np.random.seed still works);
        #a seed fixes both the walker starts and emcee's moves
        rng = np.random if seed is None else np.random.default_rng(seed)
        pos = self._init_walkers(p0, scale, nwalkers,
                mcmc_functions.lnprior_ast_sb2, prior_args,
                mcmc_functions.lnprob_ast_sb2, lnprob_args, rng=rng)

        self.ast_sb2_sampler = emcee.EnsembleSampler(
                nwalkers, ndim, mcmc_functions.lnprob_ast_sb2,
                args=lnprob_args)

        self._fit_jitter['ast_sb2_sampler'] = fit_jitter
        self._loaded_chains.pop('ast_sb2_sampler', None)
        if seed is not None:
            self.ast_sb2_sampler.random_state = np.random.RandomState(seed).get_state()
        self.ast_sb2_sampler.run_mcmc(pos, niters, progress=progress)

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
        _get_ast_sb1_mcmc_chain): the spectroscopic mass function gives M2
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

    def set_parallax_bias(self, value, err=None):

        '''
        Set the parallax zero point (mas), signed as in the Gaia column
        gaia_source.tentative_parallax_bias (typically about -0.05 mas), with
        optional 1-sigma uncertainty err. The bias is subtracted from the
        fitted parallax, plx_corr = plx - bias, and plx_corr replaces plx in
        the derived quantities that convert a0 from mas to AU (fM, K1_pred,
        a1_m_a0, and the eps that follow from them). The fits are not
        affected: the epoch astrometry is not corrected for the bias, so the
        sampled plx stays the raw parallax

        value=None removes the correction. err=None means the bias is treated
        as exact; otherwise it is drawn from N(value, err) per chain sample
        so its uncertainty propagates
        '''

        if err is not None and err < 0:
            raise ValueError('parallax bias err must be non-negative')
        if value is None:
            err = None

        self._plx_bias = value
        self._plx_bias_err = err

    def get_parallax_bias(self):
        '''Return (bias, bias_err), both None if set_parallax_bias has not been called'''
        return self._plx_bias, self._plx_bias_err

    def _draw_parallax_bias(self, n):

        '''
        n values of the parallax bias (mas) to subtract from a chain's plx:
        zeros if no bias was set, a constant array if no err was set, and
        N(bias, err) otherwise. The rng seed is fixed so repeated calls
        return the same chain, and differs from the M1 seed (see
        _get_ast_sb1_mcmc_chain) so the two sets of draws are independent
        '''

        if self._plx_bias is None:
            return np.zeros(n)

        if self._plx_bias_err is None or self._plx_bias_err == 0:
            return np.full(n, self._plx_bias, dtype=float)

        rng = np.random.default_rng(1)
        return rng.normal(self._plx_bias, self._plx_bias_err, size=n)

    def _get_flat_mcmc_samples(self, which='ast_sampler'):

        samples, lnprob = self._full_chain(which)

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

        #phi_p is sampled without bounds (the models are periodic in it), so
        #fold it into one 2pi window centred on the best sample. A plain
        #% 2pi would split a posterior that straddles 0/2pi
        i = phi_p_index[which]
        phi_best = samples[np.argmax(lnprob), i]
        samples[:, i] = phi_best + (samples[:, i] - phi_best + np.pi) % (2*np.pi) - np.pi

        return samples, lnprob

    def _full_chain(self, which):

        '''Full (n_steps, n_walkers, n_dim) samples and (n_walkers, n_steps) lnprob of which, run or loaded'''

        if which in self._loaded_chains:
            return self._loaded_chains[which]
        sampler = getattr(self, which)
        return sampler.get_chain(discard=0, thin=1), sampler.lnprobability.copy()

    def save_mcmc_chain(self, outfile, which='ast_sampler'):

        '''Save the full chain and lnprob of which (run or loaded) to outfile, for load_mcmc_chain'''

        with open(outfile, 'wb') as p:
            pickle.dump(self._full_chain(which), p)

    def load_mcmc_chain(self, infile, which='ast_sampler', fit_jitter=False):

        '''
        Read a chain written by save_mcmc_chain as which, used from then on in
        place of a run sampler. Each sampler can have its own loaded chain.
        fit_jitter says whether the saved chain was run with fit_jitter
        '''

        self._fit_jitter[which] = fit_jitter
        with open(infile, 'rb') as p:
            self._loaded_chains[which] = pickle.load(p)

    def plot_lnprob(self, ax=None, savefig=None, which='ast_sampler'):

        fig, ax, created_fig = plotutils.fig_init(ax=ax, figsize=(9, 6))

        _, lnprob = self._full_chain(which)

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

    def check_mcmc_convergence(self, which='ast_sampler', rhat_max=1.05, ess_min=400,
                               ntau_min=50, keep_frac=0.9, verbose=True):

        '''
        Convergence diagnostics for each sampled parameter of the which
        sampler, after burnin:

        tau   -- integrated autocorrelation time in steps (emcee)
        n_tau -- n_steps/tau; emcee recommends the chain be > ~50 tau long
        Rhat  -- rank-normalized split R-hat (arviz), treating each walker
                 as a chain. Ensemble walkers aren't independent, so this is
                 a weaker check for emcee than tau. Each walker is also short
                 (n_tau/2 independent draws per split half), which keeps Rhat
                 near 1 + 1/n_tau even when converged, hence the default
                 rhat_max=1.05 rather than the 1.01 used for long chains
        ESS   -- bulk effective sample size (arviz)

        A parameter is converged if Rhat <= rhat_max, ESS >= ess_min, and
        n_tau >= ntau_min. Walkers below the lnprob cutoff for more than
        1-keep_frac of their steps are dropped before computing any of
        these (stuck walkers would otherwise dominate Rhat)

        Parameters are the sampled ones, in theta order, so they include the
        RV offsets (rv_offset_<instrument>) and ln_jitter columns when the
        sampler has them. Returns a DataFrame indexed by parameter name with
        columns tau, n_tau, Rhat, ESS, converged, and fails (which checks
        failed); verbose=True also prints it with a summary line

        The thresholds are for final runs whose numbers go into a paper. For
        test and exploratory fits, judge the fit by its residuals, chi2 and
        corner plot instead. A marginal failure (e.g. Rhat ~1.05-1.1) on a
        weakly constrained parameter, such as the omega terms of a nearly
        circular orbit or ln_jitter, is expected there and is not by itself a
        reason to rerun longer, change the setup or flag the fit as bad
        '''

        #Full (n_steps, n_walkers, n_dim) chain, as in _get_flat_mcmc_samples
        samples, lnprob = self._full_chain(which)

        burnin = self.get_burnin(which)
        lnprob_cutoff = self.get_lnprob_cutoff(which)

        samples = samples[burnin:, :, :]  #n_steps, n_walkers, n_dim
        lnprob = lnprob[:, burnin:].T     #n_steps, n_walkers
        n_steps, n_walkers, n_dim = samples.shape

        #Keep walkers that are above the lnprob cutoff for at least keep_frac of the steps
        frac_good = np.mean(lnprob > lnprob_cutoff, axis=0)
        walkers_keep = np.where(frac_good >= keep_frac)[0]
        if len(walkers_keep) < 2:
            raise ValueError(f'only {len(walkers_keep)} walkers pass the lnprob cutoff; '
                             'need at least 2')
        samples = samples[:, walkers_keep, :]

        #Wrap phi_p around the best sample, as in _get_flat_mcmc_samples, so a
        #phi_p that drifts across cycles (e.g. near-circular orbits) isn't
        #reported as unconverged
        i = phi_p_index[which]
        step, walker = np.unravel_index(np.argmax(lnprob[:, walkers_keep]),
                                        lnprob[:, walkers_keep].shape)
        phi_best = samples[step, walker, i]
        samples[:, :, i] = phi_best + (samples[:, :, i] - phi_best + np.pi) % (2*np.pi) - np.pi

        #Parameter names: every chain getter puts the sampled columns first,
        #in theta order, so this matches the jitter/offset setup of the run
        param_names = list(self.get_mcmc_chain(which=which)[0].columns[:n_dim])

        #Diagnostics. arviz takes (chain, draw) = (walker, step) arrays
        #tol=0 turns off emcee's own chain-length warning; n_tau below reports it
        tau = emcee.autocorr.integrated_time(samples, tol=0)
        rhat = np.array([ float(az.rhat(samples[:, :, i].T)) for i in range(n_dim) ])
        ess = np.array([ float(az.ess(samples[:, :, i].T)) for i in range(n_dim) ])

        df_conv = pd.DataFrame({'tau': tau, 'n_tau': n_steps/tau, 'Rhat': rhat, 'ESS': ess},
                               index=param_names)

        fails = []
        for name, row in df_conv.iterrows():
            failed = []
            if row.Rhat > rhat_max:
                failed.append('Rhat')
            if row.ESS < ess_min:
                failed.append('ESS')
            if row.n_tau < ntau_min:
                failed.append('n_tau')
            fails.append(','.join(failed))
        df_conv['fails'] = fails
        df_conv['converged'] = df_conv.fails == ''

        if verbose:
            fit_jitter = self._fit_jitter.get(which, False)
            n_offsets = sum(name.startswith('rv_offset_') for name in param_names)
            print(f'{which}: {n_steps} steps after burnin ({burnin}), '
                  f'{len(walkers_keep)}/{n_walkers} walkers kept, '
                  f'jitter={fit_jitter}, {n_offsets} RV offsets')
            print(f'Thresholds: Rhat <= {rhat_max}, ESS >= {ess_min}, n_tau >= {ntau_min}')
            print()

            df_print = df_conv[['tau', 'n_tau', 'Rhat', 'ESS', 'fails']].copy()
            df_print.index = [ ('* ' if f else '  ')+name for name, f in zip(df_print.index, df_print.fails) ]
            print(df_print.to_string(formatters={'tau': '{:.1f}'.format,
                                                 'n_tau': '{:.1f}'.format,
                                                 'Rhat': '{:.4f}'.format,
                                                 'ESS': '{:.0f}'.format}))
            print()

            if df_conv.converged.all():
                print('CONVERGED: all parameters pass')
            else:
                bad = df_conv[~df_conv.converged]
                details = []
                for name, row in bad.iterrows():
                    vals = { 'Rhat': f'Rhat={row.Rhat:.3f}', 'ESS': f'ESS={row.ESS:.0f}',
                             'n_tau': f'n_tau={row.n_tau:.1f}' }
                    details.append(f'{name} ({", ".join(vals[f] for f in row.fails.split(","))})')
                print(f'Below production thresholds: {"; ".join(details)}')
                print('Note: these thresholds are for final runs reported in a paper. For '
                      'test fits, judge the fit by its residuals and chi2; a marginal Rhat or '
                      'ESS on a weakly constrained parameter (omega terms of a nearly circular '
                      'orbit, ln_jitter) is expected and not by itself a reason to rerun.')

        return df_conv

    def get_mcmc_chain(self, which='ast_sampler'):

        if which == 'ast_sampler':
            return self._get_ast_mcmc_chain(which=which)
        elif which == 'sb1_sampler':
            return self._get_sb1_mcmc_chain(which=which)
        elif which == 'ast_sb1_sampler':
            return self._get_ast_sb1_mcmc_chain(which=which)
        elif which == 'sb2_sampler':
            return self._get_sb2_mcmc_chain(which=which)
        elif which == 'ast_sb2_sampler':
            return self._get_ast_sb2_mcmc_chain(which=which)
        elif which in ('ast_sb1_sep_sampler', 'ast_sb1_sep_hgca_sampler'):
            return self._get_ast_sb1_sep_mcmc_chain(which=which)
        else:
            raise ValueError(f'which {which} sampler not recognized')

    def _get_ast_mcmc_chain(self, which='ast_sampler'):

        samples, lnprob = self._get_flat_mcmc_samples(which=which)

        ast_samples = pd.DataFrame(samples, columns=mcmc_cols)
        ast_samples['period'] = np.exp(ast_samples.lnP.values)   #period in days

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

        #Parallax with the zero point removed (equal to plx if no bias was
        #set, see set_parallax_bias); used for every mas -> AU conversion
        ast_samples['plx_corr'] = ( ast_samples.plx.values -
                                    self._draw_parallax_bias(len(ast_samples)) )

        #Astrometric mass function in Msun
        ast_samples['fM'] = ( (ast_samples.a0.values/ast_samples.plx_corr.values)**3 /
                              (ast_samples.period.values/365.25)**2 )

        #Predicted K1 (km/s) for a dark companion (eps=F2/F1=0): the
        #photocenter is the primary, so a0=a1 and
        #K1 = 2*pi*a1*sin(i)/(P*sqrt(1-e^2)). a1=a0/plx_corr in AU, P in days,
        #and AU_PER_DAY_KMS converts AU/day to km/s. Compare to the K1
        #measured from the RVs -- K1_meas/K1_pred = a1/a0 >= 1, growing with
        #the companion's light fraction
        ast_samples['K1_pred'] = ( AU_PER_DAY_KMS * 2*np.pi *
                                   (ast_samples.a0.values/ast_samples.plx_corr.values) *
                                   np.sin(ast_samples.incl.values) /
                                   (ast_samples.period.values *
                                    np.sqrt(1-ast_samples.ecc.values**2)) )

        return ast_samples, lnprob

    def _get_sb1_mcmc_chain(self, which='sb1_sampler'):

        samples, lnprob = self._get_flat_mcmc_samples(which=which)

        jitter_cols = ['ln_jitter1'] if self._fit_jitter.get(which, False) else []
        rv_samples = pd.DataFrame(samples, columns=mcmc_cols_sb1+self._rv_offset_cols()+jitter_cols)
        rv_samples['period'] = np.exp(rv_samples.lnP.values)   #period in days
        for col in jitter_cols:
            rv_samples[col[3:]] = np.exp(rv_samples[col].values)   #jitter in km/s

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

    @staticmethod
    def _add_joint_derived(joint_samples):

        '''
        Derived columns shared by the joint ast+RV chains (ast_sb1_sampler and
        ast_sb2_sampler): Tp, Campbell elements (omega_ast is the TI-implied
        value), degree angles, both mass functions, K1_pred, and the x, y
        aliases. Modifies joint_samples in place and returns it. The
        plx_corr column (see set_parallax_bias) must already be there
        '''

        #Periastron time in days relative to the reference epoch
        joint_samples['Tp'] = ( joint_samples.phi_p.values *
                                 joint_samples.period.values / (2*np.pi) )

        #Campbell elements from the TI elements (Halbwachs+2023). omega_ast is
        #the TI-implied argument of periapsis -- distinct from the free RV
        #omega column, which is only tied to omega_ast mod pi (see
        #mcmc_functions.lnprior_ast_sb1), not fixed equal to it
        a0, Omega, omega_ast, incl = gaiamock.get_Campbell_elements(
                A=joint_samples.A.values, B=joint_samples.B.values,
                F=joint_samples.F.values, G=joint_samples.G.values)

        joint_samples['a0'] = a0
        joint_samples['Omega'] = Omega
        joint_samples['omega_ast'] = omega_ast
        joint_samples['incl'] = incl

        #degree versions of the angle columns
        joint_samples['phi_p_deg'] = np.degrees(joint_samples.phi_p.values)
        joint_samples['Omega_deg'] = np.degrees(joint_samples.Omega.values)
        joint_samples['omega_deg'] = np.degrees(joint_samples.omega.values)
        joint_samples['omega_ast_deg'] = np.degrees(joint_samples.omega_ast.values)
        joint_samples['incl_deg'] = np.degrees(joint_samples.incl.values)

        #Astrometric mass function in Msun
        joint_samples['fM'] = ( (joint_samples.a0.values/joint_samples.plx_corr.values)**3 /
                                 (joint_samples.period.values/365.25)**2 )

        #Spectroscopic mass function in Msun, P in days and K1 in km/s
        #(1.0361e-7 = 1 day * (1 km/s)^3 / (2*pi*G), converted to Msun)
        joint_samples['fM_rv'] = ( 1.0361e-7 * joint_samples.period.values *
                                    joint_samples.K1.values**3 *
                                    (1 - joint_samples.ecc.values**2)**1.5 )

        #Predicted K1 (km/s) for a dark companion (a0=a1), as in
        #_get_ast_mcmc_chain. Here K1 is fit in the same chain, so
        #K1/K1_pred = a1/a0 per sample is an internal consistency check
        #(the same information as a1_m_a0 below, expressed as a ratio)
        joint_samples['K1_pred'] = ( AU_PER_DAY_KMS * 2*np.pi *
                                      (joint_samples.a0.values/joint_samples.plx_corr.values) *
                                      np.sin(joint_samples.incl.values) /
                                      (joint_samples.period.values *
                                       np.sqrt(1-joint_samples.ecc.values**2)) )

        #x, y aliases matching mcmc_cols_sb1's naming, so plot_rv_orbit/rv_model
        #can use this chain the same way as the sb1_sampler chain (phi_p is
        #already shared, see run_ast_sb1_mcmc). x, y use the free RV omega
        #(not omega_ast), matching what the likelihood evaluated
        joint_samples['x'] = ( np.sqrt(joint_samples.ecc.values) *
                                np.cos(joint_samples.omega.values) )
        joint_samples['y'] = ( np.sqrt(joint_samples.ecc.values) *
                                np.sin(joint_samples.omega.values) )

        return joint_samples

    def _get_ast_sb1_mcmc_chain(self, which='ast_sb1_sampler'):

        samples, lnprob = self._get_flat_mcmc_samples(which=which)

        jitter_cols = ['ln_jitter1'] if self._fit_jitter.get(which, False) else []
        ast_sb1_samples = pd.DataFrame(samples, columns=mcmc_cols_ast_sb1+self._rv_offset_cols()+jitter_cols)
        ast_sb1_samples['period'] = np.exp(ast_sb1_samples.lnP.values)   #period in days
        for col in jitter_cols:
            ast_sb1_samples[col[3:]] = np.exp(ast_sb1_samples[col].values)   #jitter in km/s

        #Parallax with the zero point removed (see set_parallax_bias)
        ast_sb1_samples['plx_corr'] = ( ast_sb1_samples.plx.values -
                            self._draw_parallax_bias(len(ast_sb1_samples)) )

        ast_sb1_samples = self._add_joint_derived(ast_sb1_samples)

        #Companion mass, if a primary mass estimate has been set: M1 is
        #drawn per sample (constant if no err was set, see set_M1/_draw_M1)
        #and M2 solves the spectroscopic mass function fM_rv with the
        #astrometric inclination. The rng seed is fixed so repeated calls
        #return the same chain; the M1 draws are stored as a column so the
        #derived quantities can be traced back to them
        if self._M1 is not None:
            rng = np.random.default_rng(0)
            ast_sb1_samples['M1'] = self._draw_M1(len(ast_sb1_samples), rng=rng)
            ast_sb1_samples['M2'] = utils.M2_from_mass_function(
                    ast_sb1_samples.fM_rv.values,
                    ast_sb1_samples.M1.values,
                    np.sin(ast_sb1_samples.incl.values))

            #Flux ratio eps=F2/F1 from the mass ratio q=M2/M1 and
            #r=K1/K1_pred=a1/a0 (sin i cancels in r). With the companion's
            #mass fraction B=q/(1+q) and light fraction beta=eps/(1+eps),
            #a1=B*a_rel and a0=(B-beta)*a_rel, so r=B/(B-beta) and
            #eps = q*(r-1)/(r+q). r=1 is a dark companion; r<1 gives eps<0,
            #which no flux ratio can produce -- left unclipped so tension
            #between the astrometric a0 and the RV a1 shows up in the
            #posterior. Assumes B>beta (see the a1_m_a0 note below)
            q = ast_sb1_samples.M2.values / ast_sb1_samples.M1.values
            r = ast_sb1_samples.K1.values / ast_sb1_samples.K1_pred.values
            ast_sb1_samples['q'] = q
            ast_sb1_samples['eps'] = q*(r-1)/(r+q)

        #a1 - a0 (AU) is a joint constraint on the flux ratio eps=F2/F1 and
        #M1, not eps alone -- it equals a_rel*eps/(1+eps) only when the
        #companion's mass fraction exceeds its light fraction (a1 > B2*a_rel,
        #the dark/faint-companion regime this project targets); getting eps
        #itself needs a_rel, which needs an assumed M1 (no K2 to get it from)
        a1 = (ast_sb1_samples.K1.values*u.km/u.s)*(ast_sb1_samples.period.values*u.day)*np.sqrt(1-ast_sb1_samples.ecc.values**2)/(2*np.pi*np.sin(ast_sb1_samples.incl.values))
        a1 = a1.to('AU').value
        a0_au = ast_sb1_samples.a0.values / ast_sb1_samples.plx_corr.values
        ast_sb1_samples['a1_m_a0'] = a1 - a0_au

        return ast_sb1_samples, lnprob

    def _get_ast_sb1_sep_mcmc_chain(self, which='ast_sb1_sep_sampler'):

        '''
        Chain of the RV + astrometry + separation fit (imaging_fitter), with
        the derived columns: orbital elements, the relative orbit in AU, the
        dynamical masses, the photocentre semi-major axis a0, and the
        best-fit linear astrometric terms of each sample (they are
        integrated out in the fit, not sampled)
        '''

        samples, lnprob = self._get_flat_mcmc_samples(which=which)

        jitter_cols = ['ln_jitter1'] if self._fit_jitter.get(which, False) else []
        df = pd.DataFrame(samples, columns=mcmc_cols_ast_sb1_sep+self._rv_offset_cols()+jitter_cols)
        df['period'] = np.exp(df.lnP.values)   #period in days
        for col in jitter_cols:
            df[col[3:]] = np.exp(df[col].values)   #jitter in km/s
        df['sigma_ast'] = np.exp(df.ln_sigma_ast.values)   #astrometric jitter in mas

        df['ecc'] = np.square(df.x.values) + np.square(df.y.values)
        df['omega'] = np.arctan2(df.y.values, df.x.values)
        df['incl'] = np.arccos(df.cosi.values)
        df['plx'] = 1000/df.dist.values

        df['phi_p_deg'] = np.degrees(df.phi_p.values)
        df['omega_deg'] = np.degrees(df.omega.values)
        df['Omega_deg'] = np.degrees(df.Omega.values)
        df['incl_deg'] = np.degrees(df.incl.values)

        #Time of periastron passage in days relative to the reference epoch
        #(T0 as in the RV chains, Tp as in the astrometric ones)
        df['T0'] = df.phi_p.values * df.period.values / (2*np.pi)
        df['Tp'] = df.T0.values

        #Relative orbit in AU and the total mass from Kepler's third law;
        #K1 then splits it through the mass fraction M2/(M1+M2)
        df['a_au'] = df.a_mas.values*df.dist.values/1000
        df['mtot'] = df.a_au.values**3 / (df.period.values/365.25)**2
        a1sini = ( df.K1.values*df.period.values*np.sqrt(1-df.ecc.values**2) /
                   (2*np.pi*imaging_fitter.AU_PER_DAY_KMS) )
        frac = a1sini / (df.a_au.values*np.sin(df.incl.values))
        df['M1'] = (1-frac)*df.mtot.values
        df['M2'] = frac*df.mtot.values
        df['q'] = df.M2.values/df.M1.values

        #Photocentre semi-major axis in mas, and its Thiele-Innes constants
        #as imaging_fitter builds them (gaiamock's formulas with the RV omega)
        df['a0'] = df.a_mas.values*(frac - df.flux_ratio.values/(1+df.flux_ratio.values))
        cw, sw = np.cos(df.omega.values), np.sin(df.omega.values)
        cO, sO = np.cos(df.Omega.values), np.sin(df.Omega.values)
        df['A'] = df.a0.values*(cw*cO - sw*sO*df.cosi.values)
        df['B'] = df.a0.values*(cw*sO + sw*cO*df.cosi.values)
        df['F'] = -df.a0.values*(sw*cO + cw*sO*df.cosi.values)
        df['G'] = -df.a0.values*(sw*sO - cw*cO*df.cosi.values)

        #Best-fit position offsets and proper motion of each sample
        ast_data = mcmc_functions.package_ast_data(
                self.t_ast_yr, self.psi, self.plx_factor,
                self.ast_obs, self.ast_err)
        hgca = self.hgca if which == 'ast_sb1_sep_hgca_sampler' else None
        linear = np.array([ imaging_fitter.linear_solution(theta, ast_data, hgca)
                            for theta in samples ])
        for i, col in enumerate(['ra_off', 'dec_off', 'pmra', 'pmdec']):
            df[col] = linear[:, i]

        return df, lnprob

    def _get_sb2_mcmc_chain(self, which='sb2_sampler'):

        samples, lnprob = self._get_flat_mcmc_samples(which=which)

        jitter_cols = ['ln_jitter1', 'ln_jitter2'] if self._fit_jitter.get(which, False) else []
        sb2_samples = pd.DataFrame(samples, columns=mcmc_cols_sb2+self._rv_offset_cols()+jitter_cols)
        sb2_samples['period'] = np.exp(sb2_samples.lnP.values)   #period in days
        for col in jitter_cols:
            sb2_samples[col[3:]] = np.exp(sb2_samples[col].values)   #jitter in km/s

        sb2_samples['ecc'] = ( np.square(sb2_samples.x.values) +
                               np.square(sb2_samples.y.values) )
        sb2_samples['omega'] = np.arctan2(sb2_samples.y.values, sb2_samples.x.values)

        #degree versions of the angle columns
        sb2_samples['phi_p_deg'] = np.degrees(sb2_samples.phi_p.values)
        sb2_samples['omega_deg'] = np.degrees(sb2_samples.omega.values)

        #Time of periastron passage
        sb2_samples['T0'] = sb2_samples.phi_p.values * sb2_samples.period.values / (2*np.pi)

        P = sb2_samples.period.values
        ecc = sb2_samples.ecc.values
        K1 = sb2_samples.K1.values
        K2 = sb2_samples.K2.values

        #Star 1's spectroscopic mass function, as in the sb1_sampler chain
        sb2_samples['fM'] = MSINI_CONST * P * K1**3 * (1 - ecc**2)**1.5

        #Minimum masses M sin^3(i) and the mass ratio q = M2/M1 = K1/K2
        msini = MSINI_CONST * P * (1 - ecc**2)**1.5 * (K1 + K2)**2
        sb2_samples['M1_sin3i'] = msini * K2
        sb2_samples['M2_sin3i'] = msini * K1
        sb2_samples['q'] = K1 / K2

        return sb2_samples, lnprob

    def _get_ast_sb2_mcmc_chain(self, which='ast_sb2_sampler'):

        '''
        Joint ast+SB2 chain. Beyond the columns shared with the ast_sb1_sampler
        chain (see _add_joint_derived), K2 plus the astrometric inclination
        gives everything without set_M1:

        - M1_sin3i, M2_sin3i, and q = M2/M1 = K1/K2 from the RVs alone
        - M1, M2 from the minimum masses and the astrometric sin(i)
        - a_rel (AU), the relative orbit, from (K1+K2) and sin(i)
        - eps = F2/F1 from the photocenter orbit a0/plx_corr = |B - beta|*a_rel,
          with B = q/(1+q) the companion's mass fraction and
          beta = eps/(1+eps) its light fraction

        The sign in |B - beta| can't be measured: the astrometry fixes the
        photocenter orbit only up to a 180 deg rotation on the sky (the same
        reason omega is tied to omega_ast mod pi), and that rotation doesn't
        change the RVs. eps takes beta = B - a0/a_rel (photocenter on star
        1's side, beta < B), matching the ast_sb1_sampler convention. eps_alt
        takes beta = B + a0/a_rel (photocenter on star 2's side, beta > B),
        which is only physical when B + a0/a_rel < 1. Neither is clipped, so
        an unphysical branch shows up as eps < 0 or eps_alt < 0
        '''

        samples, lnprob = self._get_flat_mcmc_samples(which=which)

        jitter_cols = ['ln_jitter1', 'ln_jitter2'] if self._fit_jitter.get(which, False) else []
        ast_sb2_samples = pd.DataFrame(samples, columns=mcmc_cols_ast_sb2+self._rv_offset_cols()+jitter_cols)
        ast_sb2_samples['period'] = np.exp(ast_sb2_samples.lnP.values)   #period in days
        for col in jitter_cols:
            ast_sb2_samples[col[3:]] = np.exp(ast_sb2_samples[col].values)   #jitter in km/s

        #Parallax with the zero point removed (see set_parallax_bias)
        ast_sb2_samples['plx_corr'] = ( ast_sb2_samples.plx.values -
                            self._draw_parallax_bias(len(ast_sb2_samples)) )

        ast_sb2_samples = self._add_joint_derived(ast_sb2_samples)

        P = ast_sb2_samples.period.values
        ecc = ast_sb2_samples.ecc.values
        K1 = ast_sb2_samples.K1.values
        K2 = ast_sb2_samples.K2.values
        sini = np.sin(ast_sb2_samples.incl.values)

        msini = MSINI_CONST * P * (1 - ecc**2)**1.5 * (K1 + K2)**2
        ast_sb2_samples['M1_sin3i'] = msini * K2
        ast_sb2_samples['M2_sin3i'] = msini * K1
        ast_sb2_samples['M1'] = ast_sb2_samples.M1_sin3i.values / sini**3
        ast_sb2_samples['M2'] = ast_sb2_samples.M2_sin3i.values / sini**3
        ast_sb2_samples['q'] = K1 / K2

        #Relative semi-major axis in AU: a sin(i) = K P sqrt(1-e^2) / (2 pi),
        #with K/AU_PER_DAY_KMS in AU/day and P in days
        a_rel = ( (K1 + K2) * P * np.sqrt(1 - ecc**2) /
                  (2*np.pi * sini * AU_PER_DAY_KMS) )
        ast_sb2_samples['a_rel'] = a_rel

        B = K1 / (K1 + K2)
        a0_au = ast_sb2_samples.a0.values / ast_sb2_samples.plx_corr.values

        beta = B - a0_au/a_rel
        beta_alt = B + a0_au/a_rel
        ast_sb2_samples['eps'] = beta / (1 - beta)
        ast_sb2_samples['eps_alt'] = beta_alt / (1 - beta_alt)

        #a1 - a0 in AU, as in the ast_sb1_sampler chain (a1 = B*a_rel)
        ast_sb2_samples['a1_m_a0'] = B*a_rel - a0_au

        return ast_sb2_samples, lnprob

    def get_orbit_solution(self, which='ast_sampler'):

        '''
        Return the adopted orbit parameters as a pandas Series: the median of
        the MCMC chain if one exists, and the nonlinear solution p0 otherwise

        For the imaging_fitter samplers (ast_sb1_sep_sampler and
        ast_sb1_sep_hgca_sampler) it is the highest-posterior sample instead:
        their linear astrometric terms are solved per sample, so they only
        go with the orbit of that same sample, and the posterior can have
        two inclination modes whose median is neither
        '''

        if which in ('ast_sb1_sep_sampler', 'ast_sb1_sep_hgca_sampler'):
            ast_samples, lnprob = self.get_mcmc_chain(which=which)
            return ast_samples.iloc[np.argmax(lnprob)]

        if hasattr(self, which) or which in self._loaded_chains:
            ast_samples, lnprob = self.get_mcmc_chain(which=which)
            return ast_samples.median()

        sol = pd.Series(self.p0, index=ti_cols)
        sol['Tp'] = sol.phi_p*sol.period/(2*np.pi)
        a0, Omega, w, incl = gaiamock.get_Campbell_elements(
                A=sol.A, B=sol.B, F=sol.F, G=sol.G)
        sol['a0'], sol['Omega'], sol['omega'], sol['incl'] = a0, Omega, w, incl

        #Parallax with the zero point removed (see set_parallax_bias; the
        #bias err is only propagated through chains), then fM and K1_pred
        #as in _get_ast_mcmc_chain
        sol['plx_corr'] = sol.plx - (self._plx_bias if self._plx_bias is not None else 0)
        sol['fM'] = (sol.a0/sol.plx_corr)**3/(sol.period/365.25)**2
        sol['K1_pred'] = ( AU_PER_DAY_KMS * 2*np.pi * (sol.a0/sol.plx_corr) *
                           np.sin(sol.incl) / (sol.period*np.sqrt(1-sol.ecc**2)) )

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
                theta_array=sol[ti_cols].values, c_funcs=c_funcs,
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

    def plot_companion_mass(self, M1vals, ax=None, savefig=None, which='sb1_sampler',
                            incl_min=30, show_uncertainty=False, nsamples=100,
                            color='black', distance=None, sep_color='xkcd:red'):

        '''
        Companion mass M2 vs orbital inclination from the RVs alone, for one
        or more assumed primary masses M1vals (Msun): the spectroscopic mass
        function of the which chain (its fM column, median) solved for M2
        at each inclination from incl_min to 90 deg

        show_uncertainty also draws the curve for nsamples random samples of
        the chain's mass function, for each M1

        With distance (pc), the constraint from each imaging separation of
        load_sep is drawn too, in sep_color with the same line style per M1.
        The separation is a_mas*g(i), with g the projection factor of the RV
        orbit at the imaging epoch, so at each inclination the measured
        separation and the distance give the relative semi-major axis in AU,
        Kepler's third law gives M1+M2, and M2 follows for the assumed M1.
        K1 is not used. M1+M2 goes as distance^3. The RV and separation
        curves of one M1 cross at the inclination and M2 that satisfy both
        '''

        fig, ax, created_fig = plotutils.fig_init(ax=ax, figsize=(9, 6))

        samples, lnprob = self.get_mcmc_chain(which=which)
        fM = np.median(samples.fM.values)

        incl = np.linspace(incl_min, 90, 200)
        sini = np.sin(np.radians(incl))

        M1vals = np.atleast_1d(M1vals)
        linestyles = ['-', '--', ':', '-.']

        rng = np.random.default_rng(0)
        for i, M1 in enumerate(M1vals):
            ls = linestyles[i % len(linestyles)]

            if show_uncertainty:
                for fM_draw in rng.choice(samples.fM.values, size=nsamples):
                    ax.plot(incl, utils.M2_from_mass_function(fM_draw, M1, sini),
                            color=color, ls=ls, lw=1, alpha=0.1, rasterized=True)

            ax.plot(incl, utils.M2_from_mass_function(fM, M1, sini), color=color, ls=ls, lw=2,
                    label=r'$M_1 = %s\ M_\odot$' % M1)

        if distance is not None:

            #keep the y range set by the RV curves; the separation curves
            #can run far outside it at low inclination
            ylim = ax.get_ylim()
            cosi = np.cos(np.radians(incl))

            def M2_from_sep(row, t_sep, sep, M1):
                #projection factor g(i) = separation for a_mas = 1
                g = np.array([ imaging_fitter.projected_sep_model(
                        np.array([t_sep]), 1.0, row.phi_p, row.x, row.y, row.period, c)[0]
                        for c in cosi ])
                a_au = sep*distance/(1000*g)
                return a_au**3/(row.period/365.25)**2 - M1

            median = samples.median()
            for t_sep, sep in zip(self.t_sep, self.sep):
                for i, M1 in enumerate(M1vals):
                    ls = linestyles[i % len(linestyles)]
                    if show_uncertainty:
                        for j in rng.choice(len(samples), size=nsamples):
                            ax.plot(incl, M2_from_sep(samples.iloc[j], t_sep, sep, M1),
                                    color=sep_color, ls=ls, lw=1, alpha=0.1, rasterized=True)
                    ax.plot(incl, M2_from_sep(median, t_sep, sep, M1), color=sep_color, ls=ls, lw=2)

            ax.set_ylim(ylim)

        ax.set_xlim(incl_min, 90)
        ax.set_xlabel(r'$\rm{Orbital\ Inclination\ [deg]}$', fontsize=25)
        ax.set_ylabel(r'$\rm{Companion\ Mass}\ [M_\odot]$', fontsize=25)
        ax.legend(edgecolor='black', fontsize=15, loc='upper right')

        return plotutils.plt_return(created_fig, fig, ax, savefig)

    def plot_sky_orbit(self, savefig=None, which='ast_sb1_sep_sampler'):

        '''
        Two-panel sky plot of the photocentre orbit for the imaging_fitter
        samplers (ast_sb1_sep_sampler or ast_sb1_sep_hgca_sampler), for the
        highest-posterior sample. Orbit only: no position offset, proper
        motion, or parallax, with the centre of mass at the origin

        Left: the orbit over one full period, with periastron joined to the
        centre of mass, an arrow in the direction of motion, the Gaia
        transits, and the photocentre position at each imaging epoch and,
        if load_hgca was called, at the Hipparcos epoch. The dashed box is
        the area of the right panel

        Right: the Gaia arc. Each transit is drawn at its model position
        shifted along the scan direction by its along-scan residual, as in
        plot_ast_orbit, with the error (astrometric jitter included) along
        the scan direction
        '''

        sol = self.get_orbit_solution(which=which)
        spsi, cpsi = np.sin(self.psi), np.cos(self.psi)

        #One period starting at periastron (years from the reference epoch)
        Tp_yr = sol.Tp/365.25
        t_full = np.linspace(Tp_yr, Tp_yr + sol.period/365.25, 3000)
        x_full, y_full = self._get_orbit_position(t_full, sol)
        x_peri, y_peri = x_full[0], y_full[0]

        #Transits: model position + along-scan residual along the scan direction
        resid = self._get_epoch_residuals_mas(sol)
        err = np.hypot(self.ast_err, sol.sigma_ast)
        x_epoch, y_epoch = self._get_orbit_position(self.t_ast_yr, sol)
        x_data = x_epoch + resid*spsi
        y_data = y_epoch + resid*cpsi

        #Square zoom box around the Gaia arc
        half_box = 0.65*max(np.ptp(x_data), np.ptp(y_data))
        x_mid = 0.5*(x_data.min() + x_data.max())
        y_mid = 0.5*(y_data.min() + y_data.max())
        t_arc = np.linspace(self.t_ast_yr.min() - 1, self.t_ast_yr.max() + 1, 1000)
        x_arc, y_arc = self._get_orbit_position(t_arc, sol)

        fig, ax = plt.subplots(1, 2, figsize=(18, 8), gridspec_kw={'wspace': 0.25})

        ax[0].plot(x_full, y_full, color='xkcd:red', lw=2, zorder=1)
        ax[0].plot([0, x_peri], [0, y_peri], color='gray', lw=1.5, zorder=2)
        ax[0].plot([x_peri], [y_peri], marker='s', ms=10, color='gray', markeredgecolor='black',
                   ls='', zorder=4, label=r'$\rm{Periastron}$')
        ax[0].plot([0], [0], marker='+', ms=16, mew=2.5, color='black', ls='', zorder=4,
                   label=r'$\rm{Centre\ of\ mass}$')
        ax[0].plot(x_data, y_data, marker='o', ms=6, color='white', markeredgecolor='black',
                   mew=1.2, ls='', zorder=3, label=r'$\rm{Gaia\ DR4}$')
        if hasattr(self, 'hgca_row'):
            t_hip = 0.5*(self.hgca_row['epoch_ra_hip'] + self.hgca_row['epoch_dec_hip']) - imaging_fitter.DR4_REF_JYEAR
            x_hip, y_hip = self._get_orbit_position(np.array([t_hip]), sol)
            ax[0].plot(x_hip, y_hip, marker='D', ms=11, color='xkcd:goldenrod', markeredgecolor='black',
                       ls='', zorder=5, label=r'$\rm{Hipparcos\ epoch}$')
        x_sep, y_sep = self._get_orbit_position(self.t_sep/365.25, sol)
        ax[0].plot(x_sep, y_sep, marker='X', ms=14, color='xkcd:azure', markeredgecolor='black',
                   ls='', zorder=5, label=r'$\rm{Imaging\ epoch}$')

        #Direction of motion, a quarter of the period after periastron
        k = len(t_full)//4
        ax[0].annotate('', xy=(x_full[k+20], y_full[k+20]), xytext=(x_full[k], y_full[k]),
                       arrowprops=dict(arrowstyle='-|>', color='black', lw=2, mutation_scale=30), zorder=6)
        ax[0].add_patch(Rectangle((x_mid - half_box, y_mid - half_box), 2*half_box, 2*half_box,
                                  fill=False, ls='--', lw=1.5, edgecolor='gray', zorder=2))
        ax[0].legend(fontsize=14, edgecolor='black', loc='best')
        ax[0].set_aspect('equal', adjustable='datalim')

        ax[1].plot(x_arc, y_arc, color='xkcd:red', lw=2, zorder=1)
        for j in range(len(resid)):
            ax[1].plot([x_data[j] - err[j]*spsi[j], x_data[j] + err[j]*spsi[j]],
                       [y_data[j] - err[j]*cpsi[j], y_data[j] + err[j]*cpsi[j]],
                       color='black', lw=1.5, zorder=2)
        ax[1].plot(x_data, y_data, marker='o', ms=8, color='white', markeredgecolor='black',
                   mew=1.5, ls='', zorder=3)
        ax[1].set_xlim(x_mid - half_box, x_mid + half_box)
        ax[1].set_ylim(y_mid - half_box, y_mid + half_box)
        ax[1].set_aspect('equal', adjustable='box')

        for a in ax:
            a.set_xlabel(r'$\Delta\alpha^*\ \rm{[mas]}$', fontsize=25)
            a.set_ylabel(r'$\Delta\delta\ \rm{[mas]}$', fontsize=25)
            a.invert_xaxis()
            a = plotutils.plotparams(a)

        #Join the dashed box to the right panel. Delta alpha* increases to
        #the left, so the box's right-hand edge is at x_mid - half_box
        for y_box, y_panel in [(y_mid + half_box, 1), (y_mid - half_box, 0)]:
            fig.add_artist(ConnectionPatch(xyA=(x_mid - half_box, y_box), coordsA=ax[0].transData,
                                           xyB=(0, y_panel), coordsB=ax[1].transAxes,
                                           color='gray', ls='--', lw=1.5))

        if savefig is not None:
            fig.savefig(savefig, bbox_inches='tight')

        return fig, ax

    def _get_parallax_factors_radec(self, t_ast_yr):

        '''
        2D parallax factors in RA and Dec at arbitrary times, from the Earth
        barycentric ephemeris. Reproduces the Gaia along-scan factors to <1%
        (the difference is Gaia's offset from the geocenter at L2)
        '''
        if self.ra0 is None or self.dec0 is None:
            raise ValueError('source position unknown: pass ra0, dec0 (deg) to load_ast_direct')
        ra = np.radians(self.ra0)
        dec = np.radians(self.dec0)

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

        #The imaging_fitter models fit an astrometric jitter, added in
        #quadrature to the along-scan errors; show the same total error
        ast_err = self.ast_err
        if 'sigma_ast' in sol.index:
            ast_err = np.hypot(self.ast_err, sol.sigma_ast)

        ax.axhline(0, color='gray', lw=1, ls='--', zorder=1)
        ax.errorbar(self.t_ast_yr, resid, yerr=ast_err,
                    marker='o', color='black', markeredgecolor='none',
                    ls='', zorder=2)

        ax.set_xlabel('Time [yr]', fontsize=20)
        ax.set_ylabel('Residuals [mas]', fontsize=20)

        return plotutils.plt_return(created_fig, fig, ax, savefig)

    def plot_sep_orbit(self, ax=None, savefig=None, which='ast_sb1_sep_sampler',
                       tmin=None, tmax=None, nsamples=100, model_color='xkcd:red'):

        '''
        Projected angular separation vs time for nsamples random draws of the
        which chain (ast_sb1_sep_sampler or ast_sb1_sep_hgca_sampler), with
        the measured separations from load_sep and a dashed line at each of
        their epochs

        Time is in days since DR4_REF_JD, as in plot_rv_orbit. tmin and tmax
        default to 1.2 periods ending 0.1 period after the last measurement
        '''

        fig, ax, created_fig = plotutils.fig_init(ax=ax, figsize=(10, 5))

        samples, lnprob = self.get_mcmc_chain(which=which)

        period = np.median(samples.period.values)
        if tmax is None:
            tmax = self.t_sep.max() + 0.1*period
        if tmin is None:
            tmin = tmax - 1.2*period
        t = np.linspace(tmin, tmax, 1000)

        rng = np.random.default_rng(0)
        for i in rng.choice(len(samples), size=min(nsamples, len(samples)), replace=False):
            row = samples.iloc[i]
            ax.plot(t, imaging_fitter.projected_sep_model(t, row.a_mas, row.phi_p, row.x, row.y,
                                                          row.period, row.cosi),
                    color=model_color, lw=1, alpha=0.1, zorder=1, rasterized=True)

        for t_sep in self.t_sep:
            ax.axvline(t_sep, color='gray', lw=1, ls='--', zorder=0)
        ax.errorbar(self.t_sep, self.sep, yerr=self.sep_err, marker='o', color='black',
                    markersize=8, ls='', zorder=3)

        ax.set_xlim(tmin, tmax)
        ax.set_ylim(bottom=0)
        ax.set_xlabel(r'$\rm{JD} - ' + f'{DR4_REF_JD:.3f}' + r'\ \rm{[d]}$', fontsize=20)
        ax.set_ylabel(r'$\rm{Separation\ [mas]}$', fontsize=20)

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

        plot_ast_corner, plot_sb1_corner, and plot_ast_sb1_corner are thin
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
            if self._fit_jitter.get(which, False):
                params = params + [ c for c in ('jitter1', 'jitter2') if c in samples.columns ]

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

    def plot_sb1_corner(self, which='sb1_sampler', **kwargs):
        '''plot_corner for the sb1_sampler chain; see plot_corner for kwargs'''
        return self.plot_corner(which=which, **kwargs)

    def plot_ast_sb1_corner(self, which='ast_sb1_sampler', **kwargs):

        '''
        truths, if given, is a dict of {column_name: true_value} -- not every
        plotted column needs an entry, corner.corner skips the truth marker
        for any column left out

        omega is the free RV parameter; omega_ast is the value implied by the
        TI elements (A, B, F, G) -- they're tied mod pi, not identical, so
        both are worth plotting together as a consistency check

        a1_m_a0 (a1-a0, in AU) is not in the default params -- pass it
        explicitly if wanted. It's a joint constraint on the flux ratio and
        M1, not the flux ratio alone (see _get_ast_sb1_mcmc_chain), and only
        equals a_rel*eps/(1+eps) when the companion's mass fraction exceeds
        its light fraction
        '''

        return self.plot_corner(which=which, **kwargs)

    def plot_sb2_corner(self, which='sb2_sampler', **kwargs):
        '''plot_corner for the sb2_sampler chain; see plot_corner for kwargs'''
        return self.plot_corner(which=which, **kwargs)

    def plot_ast_sb2_corner(self, which='ast_sb2_sampler', **kwargs):

        '''
        plot_corner for the ast_sb2_sampler chain. omega and omega_ast are
        tied mod pi, as in plot_ast_sb1_corner. The dynamical quantities
        (M1, M2, q, a_rel, eps, eps_alt) aren't in the default params -- pass
        them explicitly, e.g. params=['M1', 'M2', 'q', 'incl_deg', 'eps']
        '''

        return self.plot_corner(which=which, **kwargs)

    def plot_K1_comparison(self, which_pred='ast_sampler', which_meas='sb1_sampler',
                           ax=None, savefig=None, nbins=50, colors=None,
                           legend_kwargs=None):

        '''
        Overlay the posterior of K1_pred (the K1 implied by the astrometric
        orbit for a dark companion, a0=a1) with the K1 measured from the RVs.
        For a dark companion the two agree; a measured K1 above the prediction
        means a1 > a0, i.e. the companion contributes light (or the
        astrometric a0/incl is off)

        which_pred: chain supplying K1_pred -- 'ast_sampler' (astrometry only)
                    or 'ast_sb1_sampler' (joint)
        which_meas: chain supplying K1 -- 'sb1_sampler' (RVs only) or
                    'ast_sb1_sampler' (joint)

        The defaults compare the two fully independent fits, which share no
        data. Passing 'ast_sb1_sampler' to both is a consistency check within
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

    def plot_rv_orbit(self, ax=None, savefig=None, which='sb1_sampler',
                      legend=False, tmin=None, tmax=None, nsamples=100,
                      which_pred=None, star1_color='black',
                      star2_color='xkcd:red', sb1_model_color='xkcd:red',
                      pred_color='xkcd:azure', markers_dict=None,
                      legend_kwargs=None, include_jitter=False):

        '''
        Plot the RV model with the observed RVs, in binaryspectra's style.
        Marker shape marks the instrument, and markers are hollow (white
        fill) with a colored edge and matching error bars

        Colors: star 1's RVs are star1_color (black). For an SB1 the model
        curves are sb1_model_color (red). For an SB2 color marks the star:
        star 1's model curves and RVs are star1_color (black) and star 2's
        are star2_color (red). Each RV has the median offset of its
        offset_group (from the which chain) subtracted, so all instruments
        are shown on the reference instrument's velocity scale

        For an SB2 chain (sb2_sampler or ast_sb2_sampler, which have a K2
        column) star 2's model and RVs (RV2) are drawn too, with the same
        instrument offsets subtracted. which_pred only ever predicts star 1

        markers_dict is {instrument: marker}; the default gives each
        instrument in self.instrument_list (most RVs first) one of
        plotutils.create_markers_dict's markers

        which_pred, if given ('ast_sampler' or 'ast_sb1_sampler'), overlays
        the RV curve predicted by that chain's astrometric orbit for a dark
        companion: K1_pred in place of K1 (see _get_ast_mcmc_chain), with
        P, ecc, phi_p, and omega from the same sample, drawn in pred_color.
        gamma is the sample's fitted value if the chain has one and 0
        otherwise (ast_sampler), so the astrometry-only prediction is
        centered on zero rather than on the data

        Astrometry alone only fixes omega mod pi, and the wrong branch
        mirrors the RV curve, so each predicted sample's omega is put on the
        branch nearest the median omega of the fitted chain (which). That
        uses the RVs to break a binary degeneracy, not to set the amplitude

        legend=True adds a legend of the instruments only (loc='lower left'
        by default); the model curves aren't listed. For an SB2 each
        instrument's entry shows its star 1 and star 2 markers side by side.
        legend_kwargs is passed through to ax.legend (e.g. loc, fontsize)
        on top of the defaults

        include_jitter=True draws the error bars with the median jitter of
        the which chain added in quadrature (jitter1 for RV1, jitter2 for
        RV2); the chain must have been run with fit_jitter
        '''

        fig, ax, created_fig = plotutils.fig_init(ax=ax, figsize=(10, 6))

        rv_samples, lnprob = self.get_mcmc_chain(which=which)
        sb2 = 'K2' in rv_samples.columns

        if include_jitter and not self._fit_jitter.get(which, False):
            raise ValueError(f'{which} was not run with fit_jitter')

        if markers_dict is None:
            markers_dict = plotutils.create_markers_dict(list(self.instrument_list))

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
            ax.plot(t_grid, model, color=star1_color if sb2 else sb1_model_color,
                    lw=1, alpha=0.2, zorder=1)
            if sb2:
                model2 = mcmc_functions.rv_model(
                        t_grid, -sample.K2, sample.gamma, sample.phi_p,
                        sample.x, sample.y, sample.period)
                ax.plot(t_grid, model2, color=star2_color, lw=1, alpha=0.2, zorder=1)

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

        #hollow markers with a colored edge, binaryspectra style
        def _plot_rvs(df_instrument, rv_col, err_col, color, marker, jitter_col):
            rv_corrected = ( df_instrument[rv_col].values -
                             rv_offsets[df_instrument.offset_group.values] )
            rv_err = df_instrument[err_col].values
            if include_jitter:
                rv_err = np.sqrt(rv_err**2 + rv_samples[jitter_col].median()**2)
            return ax.errorbar(df_instrument.JD, rv_corrected,
                               yerr=rv_err,
                               color='white', markeredgecolor=color, mew=2,
                               ecolor=color, marker=marker, ls='', zorder=2)

        data_handles = []
        data_labels = []
        for instrument in self.instrument_list:
            df_instrument = self.df_rv[self.df_rv.Instrument == instrument]
            marker = markers_dict[instrument]
            e1 = _plot_rvs(df_instrument, 'RV1', 'RV1_err', star1_color, marker, 'jitter1')
            if sb2:
                e2 = _plot_rvs(df_instrument, 'RV2', 'RV2_err', star2_color, marker, 'jitter2')
                data_handles.append((e1, e2))
            else:
                data_handles.append(e1)
            data_labels.append(instrument)

        ax.set_xlim(tmin, tmax)
        ax.set_xlabel(r'$\rm{JD} - ' + f'{DR4_REF_JD:.3f}' + r'\ \rm{[d]}$', fontsize=25)
        ax.set_ylabel(r'$\rm{RV}\ \rm{[km/s]}$', fontsize=25)

        if legend:
            #instruments only -- the model curves are left to the caption
            legend_defaults = dict(edgecolor='black', fontsize=15, loc='lower left')
            if legend_kwargs is not None:
                legend_defaults.update(legend_kwargs)
            ax.legend(data_handles, data_labels,
                      handler_map={tuple: HandlerTuple(ndivide=None)},
                      **legend_defaults)

        return plotutils.plt_return(created_fig, fig, ax, savefig)

    def plot_rv_residuals(self, ax=None, savefig=None, which='sb1_sampler',
                          include_jitter=False, star1_color='black',
                          star2_color='xkcd:red', markers_dict=None):

        '''
        Plot the RV residuals (data - model) of the adopted solution vs time,
        in km/s, the RV counterpart of plot_ast_residuals. The model is the
        median of the which chain (get_orbit_solution), including its median
        instrument offsets

        Markers and colors follow plot_rv_orbit: marker shape is the
        instrument, star 1 is star1_color and, for an SB2 chain, star 2 is
        star2_color. include_jitter=True adds the median jitter to the error
        bars in quadrature, as in plot_rv_orbit
        '''

        fig, ax, created_fig = plotutils.fig_init(ax=ax, figsize=(10, 5))

        if include_jitter and not self._fit_jitter.get(which, False):
            raise ValueError(f'{which} was not run with fit_jitter')

        sol = self.get_orbit_solution(which=which)
        sb2 = 'K2' in sol.index

        if markers_dict is None:
            markers_dict = plotutils.create_markers_dict(list(self.instrument_list))

        rv_offsets = np.array([0.0] + [ sol[col] for col in self._rv_offset_cols() ])

        def _plot_resids(df_instrument, rv_col, err_col, K, color, marker, jitter_col):
            model = mcmc_functions.rv_model(
                    df_instrument.JD.values.astype(float), K, sol.gamma,
                    sol.phi_p, sol.x, sol.y, sol.period)
            model = model + rv_offsets[df_instrument.offset_group.values]
            rv_err = df_instrument[err_col].values
            if include_jitter:
                rv_err = np.sqrt(rv_err**2 + sol[jitter_col]**2)
            ax.errorbar(df_instrument.JD, df_instrument[rv_col].values - model,
                        yerr=rv_err, color='white', markeredgecolor=color, mew=2,
                        ecolor=color, marker=marker, ls='', zorder=2)

        ax.axhline(0, color='gray', lw=1, ls='--', zorder=1)

        for instrument in self.instrument_list:
            df_instrument = self.df_rv[self.df_rv.Instrument == instrument]
            marker = markers_dict[instrument]
            _plot_resids(df_instrument, 'RV1', 'RV1_err', sol.K1, star1_color,
                         marker, 'jitter1')
            if sb2:
                _plot_resids(df_instrument, 'RV2', 'RV2_err', -sol.K2, star2_color,
                             marker, 'jitter2')

        ax.set_xlabel(r'$\rm{JD} - ' + f'{DR4_REF_JD:.3f}' + r'\ \rm{[d]}$', fontsize=25)
        ax.set_ylabel(r'$\rm{Residuals}\ \rm{[km/s]}$', fontsize=25)

        return plotutils.plt_return(created_fig, fig, ax, savefig)

    def plot_flux_ratio(self, which='ast_sb1_sampler', ax=None, savefig=None,
                        nbins=50, color=None, xlim=None, legend_kwargs=None):

        '''
        Posterior of the flux ratio eps=F2/F1 from the joint chain, for the
        primary mass set with set_M1 (see _get_ast_sb1_mcmc_chain for the
        derivation). eps=0 is a dark companion; eps<0 is unphysical and means
        the RV a1 falls short of the astrometric a0 (K1 < K1_pred) -- those
        samples are kept, since a posterior piling up there is the signal
        that something is off

        xlim, if given, restricts the histogram range (the tail of eps can
        be long when K1_pred is poorly constrained)

        legend_kwargs is passed through to ax.legend (e.g. loc, fontsize)
        on top of the defaults
        '''

        #The ast_sb1_sampler chain only has eps once M1 is set; the
        #ast_sb2_sampler chain always does (its masses come from K2)
        if which == 'ast_sb1_sampler' and self._M1 is None:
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

    def plot_flux_ratio_vs_M1(self, M1_grid=None, which='ast_sb1_sampler',
                              ax=None, savefig=None, color=None,
                              max_samples=20000, show_M1=True, ylim=None):

        '''
        Flux ratio eps=F2/F1 as a function of an assumed (exact) primary mass
        M1, to show how sensitive the joint-fit eps is to M1. For each M1 on
        the grid, eps is recomputed for every chain sample exactly as in
        _get_ast_sb1_mcmc_chain (M2 from fM_rv and the astrometric
        inclination, then eps = q*(r-1)/(r+q) with r=K1/K1_pred), and the
        median and 16-84 / 2.5-97.5 percentile bands are plotted. Doesn't need
        set_M1; if M1 has been set and show_M1 is True, the adopted value (and
        its 1-sigma range) is marked

        M1_grid defaults to 0.1-3 Msun, or M1 +/- 5 err (else +/-50%) around
        the set_M1 value. max_samples thins the chain for speed (None keeps
        all samples)
        '''

        samples, _ = self.get_mcmc_chain(which=which)
        for col in ['fM_rv', 'incl', 'K1', 'K1_pred']:
            if col not in samples.columns:
                raise ValueError(f'{which} chain has no {col} column')

        if max_samples is not None and len(samples) > max_samples:
            idx = np.random.default_rng(0).choice(len(samples), max_samples, replace=False)
            samples = samples.iloc[idx]

        if M1_grid is None:
            if self._M1 is None:
                M1_grid = np.linspace(0.1, 3, 60)
            else:
                half = 5*self._M1_err if self._M1_err else 0.5*self._M1
                M1_grid = np.linspace(max(self._M1-half, 0.05), self._M1+half, 60)
        M1_grid = np.asarray(M1_grid, dtype=float)

        fM = samples.fM_rv.values
        sini = np.sin(samples.incl.values)
        r = samples.K1.values / samples.K1_pred.values

        #(n_grid, n_samples) eps for each fixed M1
        M2 = utils.M2_from_mass_function(fM[None, :], M1_grid[:, None], sini[None, :])
        q = M2 / M1_grid[:, None]
        eps = q*(r[None, :]-1)/(r[None, :]+q)
        p2, p16, p50, p84, p97 = np.percentile(eps, [2.5, 16, 50, 84, 97.5], axis=1)

        if color is None:
            color = plotutils.overlay_colors[0]

        fig, ax, created_fig = plotutils.fig_init(ax=ax, figsize=(8, 6))

        ax.fill_between(M1_grid, p2, p97, color=color, alpha=0.15, lw=0)
        ax.fill_between(M1_grid, p16, p84, color=color, alpha=0.3, lw=0)
        ax.plot(M1_grid, p50, color=color, lw=2)
        ax.axhline(0, color='black', ls=':', lw=1.5)

        if show_M1 and self._M1 is not None:
            ax.axvline(self._M1, color='black', ls='--', lw=1.5)
            if self._M1_err:
                ax.axvspan(self._M1-self._M1_err, self._M1+self._M1_err,
                           color='gray', alpha=0.15, lw=0)

        ax.set_xlim(M1_grid.min(), M1_grid.max())
        if ylim is not None:
            ax.set_ylim(ylim)

        ax.set_xlabel(r'$M_1\ \rm{[M_\odot]}$', fontsize=25)
        ax.set_ylabel(r'$\epsilon = F_2/F_1$', fontsize=25)

        return plotutils.plt_return(created_fig, fig, ax, savefig)

    def compare_mcmc_corner(self, which_list, params=None, model_labels=None,
                            colors=None, figsize=None, title_spacing=0.16,
                            savefig=None, return_fig_ax=False):

        '''
        Overlay the posterior corner plots of several samplers (e.g.
        ['ast_sampler', 'sb1_sampler', 'ast_sb1_sampler']) on a shared grid, to
        check that the individual and joint fits agree

        params defaults to the intersection of the requested chains' columns
        (only what every requested sampler actually constrains), unlike
        plot_ast_corner/plot_sb1_corner/plot_ast_sb1_corner's fixed defaults --
        pass params explicitly for anything broader; any chain missing a
        requested column is silently skipped in that panel rather than raising

        note: the 'omega' column means different things in different chains
        -- the TI-implied value in ast_sampler, the free RV parameter in
        sb1_sampler and ast_sb1_sampler (see mcmc_functions.lnprior_ast_sb1) --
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
