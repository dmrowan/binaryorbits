#Rebuild the HIP 55560 inputs from the paper folder (read only)
import json
import numpy as np
import pandas as pd
from astropy.table import Table
from binaryorbits import gaia_data, imaging_fitter

PAPER = '/Users/dmrowan/BHs/HIPS/sharkvis/HIP55560/paper'
DR4_REF_JD = 2457936.875
meta = json.load(open(f'{PAPER}/chains/orbit_samples_meta.json'))

def rv_table():
    df = pd.read_csv(f'{PAPER}/data/HIP55560_rvs.csv')
    return df.rename(columns={'RV': 'RV1', 'RV_err': 'RV1_err'})[['JD', 'RV1', 'RV1_err', 'Instrument']]

def ast_arrays():
    ast_table = Table.read(f'{PAPER}/../gaia_dr4/HIP55560_gaiadr4_epoch_astrometry.fits')
    rows = []
    for transit in ast_table:
        for ccd in range(len(transit['centroid_pos_al'])):
            rows.append({'transit_id': transit['transit_id'], 'ccd_index': ccd,
                         'obs_time_tcb': float(transit['obs_time_tcb'][ccd]),
                         'obs_time_bary_corr': float(transit['obs_time_bary_corr']),
                         'scan_pos_angle': float(transit['scan_pos_angle'][ccd]),
                         'parallax_factor_al': float(transit['parallax_factor_al']),
                         'centroid_pos_al': float(transit['centroid_pos_al'][ccd]),
                         'centroid_pos_error_al': float(transit['centroid_pos_error_al'][ccd]),
                         'used_by_agis_al': int(transit['used_by_agis_al'][ccd]) == ord('T')})
    df = pd.DataFrame(rows)
    df['obs_time_jd'] = gaia_data.TIME_ORIGIN_JD + df.obs_time_tcb/gaia_data.NS_PER_DAY
    return gaia_data.to_gaiamock_arrays(df, data_release='dr4')[:5]

HGCA_FILE = '/Users/dmrowan/src/orvara/HGCA_vEDR3.fits'
SEP_JD = np.array([meta['shark_epoch_JD']])
SEP = np.array([meta['shark_sep_mas'][0]])
SEP_ERR = np.array([meta['shark_sep_mas'][1]])
FLUX_MU, FLUX_SIGMA = meta['priors']['flux_ratio_G']
