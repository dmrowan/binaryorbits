#!/usr/bin/env python

import io
import os
import re
import time
import zipfile

from astropy.io.votable import parse
import numpy as np
import pandas as pd
import requests

from .utils import gaiamock

#Dom Rowan 2026

NS_PER_DAY = 86400e9

# JD of the Gaia time origin, from the <TIMESYS timeorigin=...> header
TIME_ORIGIN_JD = 2455197.5

DATALINK_URL = 'https://gea.esac.esa.int/data-server/data'

def download(source_id, save_dir=None, n_retries=8, timeout=300):

    '''
    Get the DR4 epoch astrometry and epoch RVS RVs of one source from the
    Gaia archive DataLink service

    With save_dir, the archive's VOTables are written there, named as the
    archive names them (e.g. EPOCH_ASTROMETRY_Gaia_DR4_<source_id>.xml), and
    a file already in save_dir is read instead of downloaded again

    Returns (df_ast, df_rv) as given by load and load_rvs. df_rv is None for
    a source with no RVS epochs
    '''

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)

    #path or in-memory file of each product; None where the source has no data
    files = {}
    for product in ['EPOCH_ASTROMETRY', 'EPOCH_PARAMETERS_RVS_SINGLE']:

        filename = f"{product}_Gaia_DR4_{source_id}.xml"
        if save_dir is not None and os.path.exists(os.path.join(save_dir, filename)):
            files[product] = os.path.join(save_dir, filename)
            continue

        params = {'ID': str(source_id),
                  'RELEASE': 'Gaia DR4',
                  'RETRIEVAL_TYPE': product,
                  'DATA_STRUCTURE': 'DATAMODEL_STANDARD',
                  'FORMAT': 'votable',
                  'VALID_DATA': 'false',
                  'USE_ZIP_ALWAYS': 'true'}

        #The archive resets connections and 500s when busy, so back off and retry
        content = None
        for attempt in range(n_retries):
            try:
                response = requests.post(DATALINK_URL, data=params, timeout=timeout)
            except requests.RequestException as err:
                print(f"{product}: {type(err).__name__} (attempt {attempt+1}/{n_retries})")
            else:
                if response.status_code == 200:
                    content = response.content
                    break
                #A bad request comes back as a 500 HTML page with a 'Message:'
                #line. Retrying won't fix those, so stop there
                message = re.search(r'Message:\s*([^\n]+)', re.sub(r'<[^>]+>', '', response.text))
                if message:
                    raise RuntimeError(f"{product}: archive error: {message.group(1)}")
                print(f"{product}: HTTP {response.status_code} (attempt {attempt+1}/{n_retries})")
            time.sleep(min(5*2**attempt, 120))

        if content is None:
            raise RuntimeError(f"{product}: no response after {n_retries} attempts")

        #One VOTable per product in the zip, or none if the source has no data
        files[product] = None
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            for name in zf.namelist():
                files[product] = io.BytesIO(zf.read(name))
                if save_dir is not None:
                    with open(os.path.join(save_dir, filename), 'wb') as f:
                        f.write(zf.read(name))
                    print(f"{product}: wrote {os.path.join(save_dir, filename)}")

    if files['EPOCH_ASTROMETRY'] is None:
        raise ValueError(f"No DR4 epoch astrometry for source_id {source_id}")

    df_ast = load(files['EPOCH_ASTROMETRY'])
    df_rv = None
    if files['EPOCH_PARAMETERS_RVS_SINGLE'] is not None:
        df_rv = load_rvs(files['EPOCH_PARAMETERS_RVS_SINGLE'])

    return df_ast, df_rv

def load(path, explode=True):
    """
    Read a DR4 epoch astrometry VOTable (path or file object) into a DataFrame

    With explode=True there is one row per CCD observation (the arraysize='*'
    columns are unpacked); otherwise one row per transit, with array cells.
    """

    votable = parse(path).get_first_table()
    df = votable.to_table().to_pandas()

    #One source per file, so these are in the header rather than the table
    for param in votable.params:
        if param.name in ('source_id', 'ra0', 'dec0'):
            df[param.name] = param.value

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

def load_rvs(path):

    '''
    Read a DR4 epoch RVS VOTable (EPOCH_PARAMETERS_RVS_SINGLE; path or file
    object) into the RV table AstrometricBinary.load_rv takes: JD, RV1,
    RV1_err, and Instrument='RVS', followed by the archive's own columns

    Only transits with rv_validity_flag set are kept. JD is barycentric TCB,
    the same scale as the epoch astrometry: obs_time_rv already includes the
    barycentric correction, so obs_time_bary_corr is not added again
    '''

    votable = parse(path).get_first_table()
    df = votable.to_table().to_pandas()
    df = df[df.rv_validity_flag].reset_index(drop=True)

    df.insert(0, 'JD', TIME_ORIGIN_JD + df.obs_time_rv)
    df.insert(1, 'RV1', df.radial_velocity.astype(np.float64))
    df.insert(2, 'RV1_err', df.radial_velocity_error.astype(np.float64))
    df.insert(3, 'Instrument', 'RVS')

    for param in votable.params:
        if param.name == 'source_id':
            df['source_id'] = param.value

    return df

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
