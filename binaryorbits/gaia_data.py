#!/usr/bin/env python

from astropy.table import Table
import numpy as np
import pandas as pd

from .utils import gaiamock

#Dom Rowan 2026

NS_PER_DAY = 86400e9

# JD of the Gaia time origin, from the <TIMESYS timeorigin=...> header
TIME_ORIGIN_JD = 2455197.5

def load(path, explode=True):
    """
    Read a DR4 prerelease epoch astrometry VOTable into a DataFrame

    With explode=True there is one row per CCD observation (the arraysize='*'
    columns are unpacked); otherwise one row per transit, with array cells.
    """

    df = Table.read(path, format='votable').to_pandas()
    if not explode:
        return df

    array_cols = [ col for col in df.columns
                  if isinstance(df[col].iloc[0], np.ndarray) ]

    #Missing CCD measurements come back masked. Floats can carry them as NaN;
    #int/bool columns have no masked values in this product, so keep them as-is
    col_dtypes = {}
    for col in array_cols:

        col_dtype = df[col].iloc[0].dtype
        col_dtypes[col] = np.float64 if col_dtype.kind == 'f' else col_dtype

        if col_dtype.kind == 'f':
            df[col] = df[col].map(lambda arr: np.ma.filled(arr.astype(np.float64), np.nan))
        else:
            df[col] = df[col].map(np.ma.getdata)

    n_ccd = len(df[array_cols[0]].iloc[0])
    df = df.explode(array_cols, ignore_index=True)
    df = df.astype(col_dtypes) #explode leaves object dtype

    #element 0 is the Sky Mapper, elements 1..9 are AF1..AF9
    df['ccd_index'] = np.tile(np.arange(n_ccd), len(df)//n_ccd)
    df['ccd'] = np.where(df.ccd_index == 0, 'SM', 'AF'+df.ccd_index.astype(str))
    df['obs_time_jd'] = TIME_ORIGIN_JD + df.obs_time_tcb/NS_PER_DAY

    return df

def by_source(path, explode=True):

    '''
    Split a DR4 epoch astrometry VOTable into {source_id: DataFrame}
    '''

    df = load(path, explode=explode)

    source_dict = {}
    for source_id, df_source in df.groupby('source_id'):
        source_dict[source_id] = df_source.reset_index(drop=True)

    return source_dict

def to_gaiamock_arrays(df_ast, data_release='dr4', use_agis_flag=True, drop_sm=True):

    '''
    Convert one source's DR4 epoch astrometry into gaiamock's five arrays

    Averages the AF CCDs of each FOV transit with inverse-variance weights, because
    gaiamock's models and its binned=True statistics assume one point per transit

    Returns (t_ast_yr, psi, plx_factor, ast_obs, ast_err, binned_df)
    '''

    #Mask out any missing measurements or errors
    mask = ( df_ast.centroid_pos_al.notna() &
             df_ast.centroid_pos_error_al.notna() &
             (df_ast.centroid_pos_error_al > 0) )
    if drop_sm:
        mask &= df_ast.ccd_index > 0
    if use_agis_flag:
        mask &= df_ast.used_by_agis_al

    df_af = df_ast[mask].copy()

    #Barycentric TCB, matching GOST's ObservationTimeAtBarycentre
    df_af['jd_bary'] = df_af.obs_time_jd + df_af.obs_time_bary_corr/NS_PER_DAY

    #Average the AF CCDs of each transit with inverse-variance weights
    transit_id_list = []
    jd_bary_list = []
    ast_obs_list = []
    ast_err_list = []
    psi_deg_list = []
    plx_factor_list = []
    n_ccd_list = []

    for transit_id, df_transit in df_af.groupby('transit_id'):

        weight = 1.0/df_transit.centroid_pos_error_al.values**2
        summed_weight = weight.sum()

        transit_id_list.append(transit_id)
        jd_bary_list.append(np.sum(weight*df_transit.jd_bary.values)/summed_weight)
        ast_obs_list.append(np.sum(weight*df_transit.centroid_pos_al.values)/summed_weight)
        ast_err_list.append(1.0/np.sqrt(summed_weight))
        psi_deg_list.append(np.sum(weight*df_transit.scan_pos_angle.values)/summed_weight)
        plx_factor_list.append(np.sum(weight*df_transit.parallax_factor_al.values)/summed_weight)
        n_ccd_list.append(len(df_transit))

    df_binned = pd.DataFrame({'transit_id': transit_id_list,
                              'jd_bary': jd_bary_list,
                              'ast_obs': ast_obs_list,
                              'ast_err': ast_err_list,
                              'psi_deg': psi_deg_list,
                              'plx_factor': plx_factor_list,
                              'n_ccd': n_ccd_list})

    df_binned = df_binned.sort_values(by='jd_bary', ascending=True)
    df_binned = df_binned.reset_index(drop=True)

    t_ast_yr = gaiamock.rescale_times_astrometry(jd=df_binned.jd_bary.values, data_release=data_release)
    psi = np.radians(df_binned.psi_deg.values)
    return t_ast_yr, psi, df_binned.plx_factor.values, df_binned.ast_obs.values, df_binned.ast_err.values, df_binned
