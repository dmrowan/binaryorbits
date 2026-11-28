#!/usr/bin/env python

import corner
from math import log10, floor
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

#Dom Rowan 2026

#Duplicated from binaryspectra.plotutils/utils, so this file has no external
#dependency on binaryspectra. fig_init drops the brokenaxes branch

def create_markers_dict(instrument_list):

    '''
    {instrument: marker} with one marker shape per instrument, in the order
    given -- same markers as binaryspectra.plotutils.create_markers_dict
    '''

    markers = ['o', 's', 'd', 'h', 'D', 'p', '*']
    if len(instrument_list) > len(markers):
        raise ValueError(f'Not enough default markers ({len(markers)}) for given '
                         f'instrument list ({len(instrument_list)}) -- pass markers_dict')

    return dict(zip(instrument_list, markers[:len(instrument_list)]))

def plotparams(ax, labelsize=15):

    if isinstance(ax, np.ndarray):
        for a in ax.reshape(-1):
            plotparams(a)
        return

    ax.minorticks_on()
    ax.yaxis.set_ticks_position('both')
    ax.xaxis.set_ticks_position('both')
    ax.tick_params(direction='in', which='both', labelsize=labelsize)
    ax.tick_params('both', length=8, width=1.8, which='major')
    ax.tick_params('both', length=4, width=1, which='minor')
    for axis in ['top', 'bottom', 'left', 'right']:
        ax.spines[axis].set_linewidth(1.5)
    return ax

def has_twin(ax):
    for other_ax in ax.figure.axes:
        if other_ax is ax:
            continue
        if other_ax.bbox.bounds == ax.bbox.bounds:
            return True
    return False

def fig_init(ax=None, use_plotparams=True, figsize=(12,6), tight=True, **kwargs):

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize, **kwargs)
        created_fig=True
    else:
        created_fig=False
        fig=None

    if created_fig and tight:
        fig.subplots_adjust(top=.98, right=.98)

    if use_plotparams and not has_twin(ax):
        ax = plotparams(ax)

    return fig, ax, created_fig

def plt_return(created_fig, fig, ax, savefig, dpi=300):
    if created_fig:
        if savefig is not None:
            fig.savefig(savefig, dpi=dpi)
            return
        else:
            plt.show()
            return
    else:
        return ax

def round_val_err(val, err, err_upper=None, as_string=False):

    if np.isnan(err):
        return str(round(val, 3))

    if err_upper is not None:
        return round_val_err_uneven(val, err, err_upper)
    else:
        n = int(-1*np.floor(np.log10(err)))

        if n < 0:
            if as_string:
                return r'$'+str(int(round(val, n)))+r'\pm'+str(int(round(err,n)))+'$'
            else:
                return int(round(val, n)), int(round(err, n))
        else:
            if as_string:
                return r'$'+str(round(val, n))+r'\pm'+str(round(err, n))+'$'
            return round(val, n), round(err, n)

def round_val_err_uneven(val, err_lower, err_upper):

    ndigits_lower = -int(floor(log10(abs(err_lower))))
    ndigits_upper = -int(floor(log10(abs(err_upper))))

    ndigits = np.max([ndigits_lower, ndigits_upper])

    if ndigits <= 0:
        if round(err_upper, ndigits_upper) == round(err_lower, ndigits_lower):
            if ndigits_upper >= ndigits_lower:
                return round_val_err(val, err_upper, as_string=True)
            else:
                return round_val_err(val, err_lower, as_string=True)
        val_string = str(int(round(val, ndigits)))
        upper_string = str(int(round(err_upper, ndigits)))
        lower_string = str(int(round(err_lower, ndigits)))
    else:
        if round(err_upper, ndigits_upper) == round(err_lower, ndigits_lower):
            if ndigits_upper >= ndigits_lower:
                return round_val_err(val, err_upper, as_string=True)
            else:
                return round_val_err(val, err_lower, as_string=True)
        val_string = '{0:.{1}f}'.format(val, ndigits)
        upper_string = '{0:.{1}f}'.format(err_upper, ndigits_upper)
        lower_string = '{0:.{1}f}'.format(err_lower, ndigits_lower)

    return r'$'+val_string+r'^{+'+upper_string+r'}_{-'+lower_string+r'}$'

#Duplicated (and simplified) from binaryseds.plotutils.overlay_corner. That
#version also draws a dashed guide line for parameters a model held fixed
#(e.g. distance); AstrometricBinary's samplers don't have a "held fixed"
#concept, they're just different models with different column sets, so a
#missing column is simply skipped rather than drawn as a guide line

overlay_colors = ['xkcd:red', 'xkcd:azure', 'xkcd:green',
                  'xkcd:orange', 'xkcd:purple']

def overlay_corner(samples_list, params, labels, units, model_labels=None,
                   colors=None, figsize=None, title_spacing=0.16,
                   savefig=None, return_fig_ax=False):

    '''
    Overlay the posterior corner plots of several models on a shared grid:
    the diagonal shows the overlaid 1D marginal histograms and the lower
    triangle the overlaid 2D confidence contours, one color per model. A
    model missing a given column is skipped in that panel. Drawn directly
    (rather than through corner.corner) since corner requires every model to
    share the same dimensionality, which breaks as soon as the models don't
    share every column
    '''

    n = len(params)

    if colors is None:
        colors = [ overlay_colors[i % len(overlay_colors)]
                  for i in range(len(samples_list)) ]
    if model_labels is None:
        model_labels = [ f'Model {i+1}' for i in range(len(samples_list)) ]

    if figsize is None:
        figsize = (n+4, n+4)

    #shared per-parameter axis ranges so the 1D histograms and 2D contours
    #line up across models
    ranges = {}
    for p in params:
        vals = np.concatenate([ s[p].to_numpy() for s in samples_list if p in s.columns ])
        lo, hi = np.nanmin(vals), np.nanmax(vals)
        pad = 0.05*(hi-lo) if hi > lo else 0.05*np.abs(hi) + 1e-6
        ranges[p] = (lo-pad, hi+pad)

    fig, ax = plt.subplots(n, n, figsize=figsize)
    ax = np.atleast_2d(ax)

    for i in range(n):
        for j in range(n):

            a = ax[i,j]

            #corner only uses the lower triangle and the diagonal
            if j > i:
                a.axis('off')
                continue

            px, py = params[j], params[i]

            for m, s in enumerate(samples_list):

                if i == j:
                    #diagonal: 1D marginal
                    if px in s.columns:
                        a.hist(s[px].to_numpy(), bins=20, range=ranges[px],
                              density=True, histtype='step', lw=3,
                              color=colors[m])
                        a.axvline(np.median(s[px]), color=colors[m],
                                 lw=2, ls='--')
                    continue

                #lower triangle: 2D contour, only when both columns exist
                if px in s.columns and py in s.columns:
                    corner.hist2d(s[px].to_numpy(), s[py].to_numpy(), ax=a,
                                  bins=20, range=[ranges[px], ranges[py]],
                                  color=colors[m], plot_datapoints=False,
                                  plot_density=False)

            a.set_xlim(ranges[px])
            if i != j:
                a.set_ylim(ranges[py])

    #x labels on the bottom row, y labels on the first column, matching the
    #corner package layout
    for i in range(n):
        for j in range(i+1):

            a = ax[i,j]
            a = plotparams(a)

            if i == j:
                a.set_yticklabels([])
            elif j == 0:
                a.set_ylabel(labels[i], fontsize=18)
            else:
                a.set_yticklabels([])

            if i == n-1:
                a.set_xlabel(labels[j], fontsize=18)
            else:
                a.set_xticklabels([])

    #stacked, color-matched titles above each diagonal panel
    for i in range(n):
        a = ax[i,i]
        for m, s in enumerate(samples_list):
            if params[i] not in s.columns:
                continue
            y = 1.10 + title_spacing*(len(samples_list)-1-m)
            vals = s[params[i]].to_numpy()
            med = np.median(vals)
            lower_err = med - np.quantile(vals, 0.16)
            upper_err = np.quantile(vals, 0.84) - med
            try:
                title = round_val_err(med, lower_err, upper_err) + ' ' + units[i]
            except:
                title = 'title failed'
            a.text(0.5, y, title, color=colors[m], fontsize=12,
                  ha='center', va='bottom', transform=a.transAxes)

    #legend in the empty upper-right corner
    handles = [ Line2D([0], [0], color=colors[m], lw=3)
               for m in range(len(samples_list)) ]
    fig.legend(handles, model_labels, loc='upper right',
              bbox_to_anchor=(0.95, 0.95), fontsize=15, edgecolor='black')

    #leave headroom above the top row for the stacked per-model titles
    fig.subplots_adjust(top=.90, right=.95)

    if return_fig_ax:
        return fig, ax
    if savefig is None:
        plt.show()
    else:
        fig.savefig(savefig)
