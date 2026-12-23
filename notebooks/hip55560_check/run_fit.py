#!/usr/bin/env python

'''
Short HIP 55560 run of the RV + Gaia astrometry + separation + HGCA model
through AstrometricBinary, starting from an RV-only fit, with a corner plot
against the posterior stored by the paper notebook. Reads the paper folder,
writes only here and to the directory given as argv[1] (the chain)
'''

import sys
import time
import numpy as np
import pandas as pd
import emcee
import corner
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from binaryorbits import AstrometricBinary
import inputs

chain_dir = sys.argv[1]
use_hgca = True
which = 'ast_sb1_sep_hgca_sampler'

ab = AstrometricBinary('HIP55560')
ab.load_ast_direct(*inputs.ast_arrays())
ab.load_rv(inputs.rv_table())
ab.load_sep(inputs.SEP_JD, inputs.SEP, inputs.SEP_ERR)
ab.load_hgca(inputs.HGCA_FILE, 55560)
print('reference instrument and offsets:', ab.offset_instruments)

#RV-only fit. guess = (K1, gamma, phi_p, ecc, omega, period), phi_p at the DR4 epoch
t0 = time.time()
ab.run_sb1_mcmc((3.86, 0.8, -2.45, 0.56, np.radians(289) - 2*np.pi, 16471.0),
                niters=8000, nwalkers=48, fit_jitter=True, period_max=20000.0,
                progress=False, seed=1)
ab.set_burnin('sb1_sampler', 4000)
print(f'RV-only fit: {time.time()-t0:.0f} s')

#Joint fit, walkers started from the RV-only chain
t0 = time.time()
niters, burnin = 30000, 15000
ab.run_ast_sb1_sep_mcmc(init_from='sb1_sampler', niters=niters, nwalkers=60, fit_jitter=True,
                        use_hgca=use_hgca, period_max=20000.0,
                        flux_ratio_mu=inputs.FLUX_MU, flux_ratio_sigma=inputs.FLUX_SIGMA,
                        moves=[(emcee.moves.DEMove(), 0.9), (emcee.moves.DEMove(gamma0=1.0), 0.1)],
                        progress=False, seed=2)
print(f'joint fit: {time.time()-t0:.0f} s, acceptance {np.median(getattr(ab, which).acceptance_fraction):.3f}')
ab.save_mcmc_chain(f'{chain_dir}/hip55560_{which}.pickle', which=which)

#lnprob of every walker, to see the burn-in from the uniform cosi/Omega start
lnp = getattr(ab, which).lnprobability
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(lnp.T, lw=0.4, color='black', alpha=0.5, rasterized=True)
ax.axvline(burnin, color='red')
ax.set_ylim(np.median(lnp[:, -1]) - 60, lnp.max() + 5)
ax.set_xlabel('step'); ax.set_ylabel('ln p')
fig.savefig('lnprob.png', dpi=120)
final = lnp[:, burnin:].mean(axis=1)
print('walkers more than 20 below the best mean lnprob after burn-in:', int(np.sum(final < final.max() - 20)), 'of', len(final))

ab.set_burnin(which, burnin)
ab.set_lnprob_cutoff(which, np.median(lnp[:, burnin:]) - 30)
new, _ = ab.get_mcmc_chain(which=which)
new = new.iloc[::10]

paper = pd.read_parquet(f'{inputs.PAPER}/chains/orbit_samples.parquet')
paper = paper.rename(columns={'flux_ratio_G': 'flux_ratio'})

cols = ['K1', 'period', 'ecc', 'omega_deg', 'a_mas', 'incl_deg', 'Omega_deg', 'dist',
        'flux_ratio', 'sigma_ast', 'M1', 'M2']
rows = []
for c in cols:
    qn, qp = np.quantile(new[c], [0.16, 0.5, 0.84]), np.quantile(paper[c], [0.16, 0.5, 0.84])
    rows.append({'param': c, 'new': qn[1], 'new_lo': qn[1]-qn[0], 'new_hi': qn[2]-qn[1],
                 'paper': qp[1], 'paper_lo': qp[1]-qp[0], 'paper_hi': qp[2]-qp[1],
                 'shift_sigma': (qn[1]-qp[1])/(0.5*(qp[2]-qp[0]))})
table = pd.DataFrame(rows).set_index('param')
print(table.round(4).to_string())
table.to_csv('posterior_comparison.csv')

plt.rcParams['text.usetex'] = False
rng = [(min(new[c].quantile(0.001), paper[c].quantile(0.001)),
        max(new[c].quantile(0.999), paper[c].quantile(0.999))) for c in cols]
fig = corner.corner(paper[cols], labels=cols, range=rng, color='black', plot_datapoints=False,
                    plot_density=False, levels=(0.393, 0.865), hist_kwargs=dict(density=True, lw=2))
corner.corner(new[cols], fig=fig, range=rng, color='tab:red', plot_datapoints=False,
              plot_density=False, levels=(0.393, 0.865), hist_kwargs=dict(density=True, lw=2))
fig.suptitle('HIP 55560: paper posterior (black) vs binaryorbits imaging_fitter, short run (red)', fontsize=22)
fig.savefig('corner_vs_paper.png', dpi=90)
print('done')
