# ===================== GROUP-LEVEL SVC (within-ROI) for searchlight RSA =====================
# Row-wise colorbars: for each ROI (row), we find the largest magnitude across all models/columns
# and use that as vmax for every plot in that row (vmin=-vmax if two-sided, else 0).
#
# Adds permutation-based voxelwise FWE (max-|t|) within each ROI and plots at ROI-specific
# MNI coordinates on an anatomical underlay, with CONSISTENT colorbars per ROI across labels.
# Requirements: nilearn, numpy, pandas, scipy, matplotlib

import os, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import nibabel as nib
from scipy import stats

from nilearn.glm.second_level import SecondLevelModel
from nilearn.glm import threshold_stats_img
from nilearn.reporting import get_clusters_table
from nilearn import plotting, datasets
from nilearn.maskers import NiftiMasker
plt.rcParams['font.family'] = 'Arial'

base_dir  = r'S:\GVuilleumier\GVuilleumier\groups\jies\Spatial_Navigation\Final_data'
data_dir  = os.path.join(base_dir, 'GLM', 'Inter_RSA_16cons', 'both_regression_RSA_searchlight_noROUTE')
mask_dir  = os.path.join(base_dir, 'Atlas', 'ROIs')

anat_img_path = os.path.join(base_dir, 'Atlas', 'tpl-MNI152NLin2009cAsym_res-01_desc-brain_T1w.nii.gz')
if not os.path.exists(anat_img_path):
    anat_img_path = None  

roi_masks = {
    'RSC' : os.path.join(mask_dir, 'RSC_mask.nii.gz'),
    'PHG' : os.path.join(mask_dir, 'PHC_mask.nii.gz'),  # PHC/PHG
    'SPC' : os.path.join(mask_dir, 'SPC_mask.nii.gz'),
    'HPC' : os.path.join(mask_dir, 'H_mask.nii.gz'),    # hippocampus
}

roi_peaks = {
    'RSC': (10, -47, 3),
    'PHG': (34, -30, -26),
    'SPC': (7, -60, 58),
    'HPC': (28, -20, -20),
}

targets = [
    ('sub-*_beta_allo.nii.gz',    'beta_allo',    True),
    ('sub-*_beta_ego.nii.gz',     'beta_ego',     True),
    ('sub-*_beta_distance.nii.gz',     'beta_distance',     True),
    # ('sub-*_beta_route.nii.gz',   'beta_route',   True),
    ('sub-*_beta_task.nii.gz',    'beta_task',    True),
    ('sub-*_uniqR2_allo.nii.gz',  'uniqR2_allo',  False),
    ('sub-*_uniqR2_ego.nii.gz',   'uniqR2_ego',   False),
    ('sub-*_uniqR2_distance.nii.gz',   'uniqR2_distance',   False),
    # ('sub-*_uniqR2_route.nii.gz', 'uniqR2_route', False),
    ('sub-*_uniqR2_task.nii.gz',  'uniqR2_task',  False),
]

FDR_Q      = 0.01
CLUSTER_P  = 0.001
CLUSTER_K  = 20

N_PERM     = 5000 
FWE_ALPHA  = 0.01
RNG_SEED   = 42
rng = np.random.default_rng(RNG_SEED)


VRANGE_PERCENTILE = 99.0    
ROW_VMAX = {}               

def _load_anat_underlay(anat_img_path=None):
    if anat_img_path is not None and os.path.exists(anat_img_path):
        return nib.load(anat_img_path)
    try:
        return datasets.load_mni152_template(resolution=2)
    except Exception:
        return None

def _one_sample_t(X):
    """One-sample t-statistic across subjects per voxel (X: n_subj x n_vox)."""
    n = X.shape[0]
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0, ddof=1)
    se = sd / np.sqrt(n)
    t = np.divide(mu, se, out=np.zeros_like(mu), where=se > 0)
    return t

def _perm_fwe_signflip(X, two_sided=True, n_perm=N_PERM, alpha=FWE_ALPHA, rng=rng):
    """Permutation-based voxelwise FWE using max-|t| (or max-t)."""
    n_subj, _ = X.shape

    t_obs = _one_sample_t(X)
    max_stats = np.empty(n_perm, dtype=float)

    for i in range(n_perm):
        flips = rng.choice([-1, 1], size=(n_subj, 1), replace=True)
        t_perm = _one_sample_t(X * flips)
        max_stats[i] = np.nanmax(np.abs(t_perm)) if two_sided else np.nanmax(t_perm)

    t_crit = np.quantile(max_stats, 1 - alpha)
    abs_obs = np.abs(t_obs) if two_sided else t_obs
    sorted_max = np.sort(max_stats)
    rank = np.searchsorted(sorted_max, abs_obs, side='right')
    p_fwe = (1 + (n_perm - rank)) / (n_perm + 1)

    return {'t_obs': t_obs, 't_crit': t_crit, 'p_fwe': p_fwe}

def _update_row_vmax(roi_name, arr, two_sided=True):
    """Update ROW_VMAX[roi] using current array."""
    global ROW_VMAX
    if VRANGE_PERCENTILE is None:
        vmax_here = float(np.nanmax(np.abs(arr))) if two_sided else float(np.nanmax(arr))
    else:
        vmax_here = float(np.nanpercentile(np.abs(arr), VRANGE_PERCENTILE)) if two_sided \
                    else float(np.nanpercentile(arr, VRANGE_PERCENTILE))
    if not np.isfinite(vmax_here) or vmax_here <= 0:
        vmax_here = 0.0
    ROW_VMAX[roi_name] = max(ROW_VMAX.get(roi_name, 0.0), vmax_here)

def _rowwise_vrange(roi_name, two_sided=True):
    """Return (vmin, vmax) for this ROI, using the row-wise vmax (fallback to 1.0)."""
    vmax = ROW_VMAX.get(roi_name, 1.0)
    if vmax <= 0:
        vmax = 1.0
    vmin = -vmax if two_sided else 0.0
    return vmin, vmax

def _plot_with_roi_coords(stat_img, threshold, title, out_png, roi_name, bg_img=None, vmin=None, vmax=None):
    coords = roi_peaks.get(roi_name, None)
    display = plotting.plot_stat_map(
        stat_img,
        threshold=threshold,
        display_mode='ortho' if coords else 'z',
        cut_coords=coords if coords else range(-20, 40, 5),
        black_bg=False,
        colorbar=True,
        bg_img=bg_img,
        annotate=False,
        draw_cross=False,
        vmin=vmin,
        vmax=vmax,
    )
    display.savefig(out_png, dpi=300)
    plt.close()

def _plot_xslice(stat_img, threshold, out_png, roi_name, bg_img=None, vmin=None, vmax=None):
    x = roi_peaks.get(roi_name, (0, 0, 0))[0]
    display = plotting.plot_stat_map(
        stat_img,
        threshold=threshold,
        display_mode='x',
        cut_coords=[x],
        black_bg=False,
        colorbar=True,
        bg_img=bg_img,
        annotate=False,
        draw_cross=False,
        vmin=vmin,
        vmax=vmax,
    )
    display.savefig(out_png, dpi=300)
    plt.close()

def run_second_level(img_paths, label, out_dir, mask_img, roi_name, two_sided=True, bg_img=None, collect_only=False):
    """If collect_only=True, only compute t_obs and update ROW_VMAX, no outputs."""
    N = len(img_paths)
    if N < 3:
        print(f"[{roi_name} | {label}] n={N} (<3). Skipping.")
        return
    os.makedirs(out_dir, exist_ok=True)

    # ---------- Parametric SVC ----------
    design_matrix = pd.DataFrame({'intercept': np.ones(N)})
    slm = SecondLevelModel(mask_img=mask_img).fit(img_paths, design_matrix=design_matrix)

    z_map = slm.compute_contrast('intercept', output_type='z_score')

    # --- (A) FDR within ROI ---
    thr_fdr_map, thr_fdr = threshold_stats_img(
        z_map, alpha=FDR_Q, height_control='fdr', two_sided=two_sided
    )

    # --- (B) Cluster p<.001 within ROI ---
    thr_clu_map, thr_clu = threshold_stats_img(
        z_map, alpha=CLUSTER_P, height_control='fpr',
        cluster_threshold=CLUSTER_K, two_sided=two_sided
    )

    # ---------- (C) Permutation voxelwise FWE ----------
    masker = NiftiMasker(mask_img=mask_img)
    X = masker.fit_transform(img_paths)

    perm_res = _perm_fwe_signflip(
        X, two_sided=two_sided, n_perm=N_PERM, alpha=FWE_ALPHA,
        rng=np.random.default_rng(RNG_SEED)
    )
    t_obs, t_crit, p_fwe = perm_res['t_obs'], perm_res['t_crit'], perm_res['p_fwe']

    _update_row_vmax(roi_name, t_obs, two_sided=two_sided)
    if collect_only:
        return

    out_prefix = os.path.join(out_dir, f'group_{label}')
    z_map.to_filename(out_prefix + '_zmap.nii.gz')

    p_map = slm.compute_contrast('intercept', output_type='p_value')
    p_map.to_filename(out_prefix + '_pmap.nii.gz')

    thr_fdr_map.to_filename(out_prefix + f'_SVC_FDR_q{FDR_Q:.3f}.nii.gz')
    thr_clu_map.to_filename(out_prefix + f'_SVC_cluster_p{CLUSTER_P}_k{CLUSTER_K}.nii.gz')

    t_map_img     = masker.inverse_transform(t_obs)
    p_fwe_map_img = masker.inverse_transform(p_fwe)
    thr_bool      = (np.abs(t_obs) >= t_crit) if two_sided else (t_obs >= t_crit)
    thr_map_img   = masker.inverse_transform(thr_bool.astype(float))

    t_map_img.to_filename(out_prefix + '_perm_tmap.nii.gz')
    p_fwe_map_img.to_filename(out_prefix + '_perm_voxFWE_pmap.nii.gz')
    thr_map_img.to_filename(out_prefix + f'_perm_voxFWE_alpha{FWE_ALPHA}.nii.gz')

    vmin, vmax = _rowwise_vrange(roi_name, two_sided=two_sided)

    _plot_with_roi_coords(
        thr_fdr_map, thr_fdr,
        title=f'{label} — SVC (FDR q<{FDR_Q})',
        out_png=out_prefix + '_SVC_FDR.png',
        roi_name=roi_name, bg_img=bg_img, vmin=vmin, vmax=vmax
    )
    get_clusters_table(thr_fdr_map, stat_threshold=thr_fdr, cluster_threshold=0)\
        .to_csv(out_prefix + '_SVC_FDR_clusters.csv', index=False)

    _plot_with_roi_coords(
        thr_clu_map, thr_clu,
        title=f'{label} — SVC (cluster p<{CLUSTER_P}, k≥{CLUSTER_K})',
        out_png=out_prefix + '_SVC_cluster.png',
        roi_name=roi_name, bg_img=bg_img, vmin=vmin, vmax=vmax
    )
    get_clusters_table(thr_clu_map, stat_threshold=thr_clu, cluster_threshold=CLUSTER_K)\
        .to_csv(out_prefix + '_SVC_cluster_table.csv', index=False)

    _plot_with_roi_coords(
        t_map_img, t_crit,
        title=f'{label} — Perm voxelwise FWE α<{FWE_ALPHA}, t≥{t_crit:.2f}',
        out_png=out_prefix + '_perm_voxFWE.png',
        roi_name=roi_name, bg_img=bg_img, vmin=vmin, vmax=vmax
    )
    _plot_xslice(
        t_map_img, t_crit,
        out_png=out_prefix + '_perm_voxFWE_x.png',
        roi_name=roi_name, bg_img=bg_img, vmin=vmin, vmax=vmax
    )
    get_clusters_table(t_map_img, stat_threshold=t_crit, cluster_threshold=0)\
        .to_csv(out_prefix + '_perm_voxFWE_clusters.csv', index=False)

bg_img = _load_anat_underlay(anat_img_path)


print("\n=== PASS 1: Collecting per-ROI (row-wise) vmax ===")
for roi_name, roi_mask in roi_masks.items():
    for pattern, label, two_sided in targets:
        img_paths = sorted(glob.glob(os.path.join(data_dir, pattern)))
        run_second_level(img_paths, label, out_dir=os.path.join(data_dir, f'group_level_SVC_{roi_name}'),
                         mask_img=roi_mask, roi_name=roi_name, two_sided=two_sided,
                         bg_img=None, collect_only=True)

for r, v in ROW_VMAX.items():
    print(f"  ROI {r}: row-wise vmax = {v:.3f}")


print("\n=== PASS 2: Plotting with fixed row-wise vmax per ROI ===")
for roi_name, roi_mask in roi_masks.items():
    out_dir_roi = os.path.join(data_dir, f'group_level_SVC_{roi_name}')
    for pattern, label, two_sided in targets:
        img_paths = sorted(glob.glob(os.path.join(data_dir, pattern)))
        run_second_level(img_paths, label, out_dir_roi, roi_mask,
                         roi_name=roi_name, two_sided=two_sided, bg_img=bg_img, collect_only=False)

print("\nDone. Check each ROI folder under:", data_dir)
