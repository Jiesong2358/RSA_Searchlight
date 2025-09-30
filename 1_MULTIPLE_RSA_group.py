# ===================== GROUP-LEVEL RSA (β and unique ΔR²) =====================
# Requirements: pip install nilearn numpy pandas
# Run this after the subject-level searchlight has produced per-subject NIfTIs.

import os, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from nilearn.glm.second_level import SecondLevelModel
from nilearn.glm import threshold_stats_img
from nilearn.reporting import get_clusters_table
from nilearn import plotting
import nibabel as nib

from nilearn.maskers import NiftiMasker

base_dir = r'S:\GVuilleumier\GVuilleumier\groups\jies\Spatial_Navigation\Final_data'
data_dir = os.path.join(base_dir, 'GLM', 'Inter_RSA_16cons', 'both_regression_RSA_searchlight_noROUTE')

out_dir = os.path.join(data_dir, 'group_level')
os.makedirs(out_dir, exist_ok=True)

template_candidate = sorted(glob.glob(os.path.join(data_dir, '*.nii.gz')))[0]
template_img = nib.load(template_candidate)

targets = [
    ('sub-*_beta_allo.nii.gz',   'beta_allo',   True),
    ('sub-*_beta_ego.nii.gz',    'beta_ego',    True),
    ('sub-*_beta_distance.nii.gz',    'beta_distance',    True),
    # ('sub-*_beta_route.nii.gz',  'beta_route',  True),
    ('sub-*_beta_task.nii.gz',   'beta_task',   True),
    ('sub-*_uniqR2_allo.nii.gz', 'uniqR2_allo', False),
    ('sub-*_uniqR2_ego.nii.gz',  'uniqR2_ego',  False),
    ('sub-*_uniqR2_distance.nii.gz',  'uniqR2_distance',  False),
    # ('sub-*_uniqR2_route.nii.gz','uniqR2_route',False),
    ('sub-*_R2.nii.gz',          'R2_task',    False),
    ('sub-*_R2.nii.gz',          'R2_total',    False),

]

# (A) FDR
FDR_Q = 0.05
# (B) Cluster-forming uncorrected voxelwise p
CLUSTER_P = 0.001
CLUSTER_K = 20

# (C) Permutation voxelwise FWE ---
N_PERM     = 5000   
FWE_ALPHA  = 0.000001   # target FWE (voxelwise) threshold
RNG_SEED   = 42
rng = np.random.default_rng(RNG_SEED)

def _one_sample_t(X):
    """X: shape (n_subj, n_vox). Return t per voxel."""
    n = X.shape[0]
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0, ddof=1)
    se = sd / np.sqrt(n)
    t = np.divide(mu, se, out=np.zeros_like(mu), where=se > 0)
    return t

def _perm_fwe_signflip(X, two_sided=True, n_perm=N_PERM, alpha=FWE_ALPHA, rng=rng):
    """Permutation-based voxelwise FWE using max-|t| (or max-t) over voxels."""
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

    thr_bool = (abs_obs >= t_crit)
    return {
        't_obs': t_obs,
        't_crit': t_crit,
        'p_fwe': p_fwe,
        'thr_bool': thr_bool,
    }

def run_second_level(img_paths, label, two_sided=True):
    N = len(img_paths)
    if N < 3:
        print(f"[{label}] Not enough subjects found (n={N}). Skipping.")
        return

    print(f"[{label}] N={N} maps")

    design_matrix = pd.DataFrame({'intercept': np.ones(N)})

    slm = SecondLevelModel(mask_img=None)  # set mask_img if you want a specific mask
    slm = slm.fit(img_paths, design_matrix=design_matrix)

    z_map = slm.compute_contrast('intercept', output_type='z_score')
    p_map = slm.compute_contrast('intercept', output_type='p_value')

    z_path = os.path.join(out_dir, f'group_{label}_zmap.nii.gz')
    p_path = os.path.join(out_dir, f'group_{label}_pmap.nii.gz')
    z_map.to_filename(z_path)
    p_map.to_filename(p_path)

    # ----- (A) FDR q<.05 -----
    thr_fdr_map, thr_fdr = threshold_stats_img(
        z_map, alpha=FDR_Q, height_control='fdr', two_sided=two_sided
    )
    thr_fdr_path = os.path.join(out_dir, f'group_{label}_FDR_q{FDR_Q:.3f}.nii.gz')
    thr_fdr_map.to_filename(thr_fdr_path)

    plotting.plot_stat_map(
        thr_fdr_map,
        threshold=thr_fdr,
        display_mode='z',
        cut_coords=range(-10, 70, 10),
        colorbar=True,
        title=f'{label} — FDR q<{FDR_Q}'
    ).savefig(os.path.join(out_dir, f'group_{label}_FDR.png'), dpi=300); plt.close()

    table_fdr = get_clusters_table(thr_fdr_map, stat_threshold=thr_fdr, cluster_threshold=0)
    table_fdr.to_csv(os.path.join(out_dir, f'group_{label}_FDR_clusters.csv'), index=False)

    # ----- (B) Cluster-level with voxelwise p<.001 + extent -----
    thr_clu_map, thr_clu = threshold_stats_img(
        z_map,
        alpha=CLUSTER_P,
        height_control='fpr',
        cluster_threshold=CLUSTER_K,
        two_sided=two_sided
    )
    thr_clu_path = os.path.join(out_dir, f'group_{label}_cluster_p{CLUSTER_P}_k{CLUSTER_K}.nii.gz')
    thr_clu_map.to_filename(thr_clu_path)

    plotting.plot_stat_map(
        thr_clu_map,
        threshold=thr_clu,
        display_mode='z',
        cut_coords=range(-10, 70, 10),
        colorbar=True,
        title=f'{label} — cluster p<{CLUSTER_P}, k≥{CLUSTER_K}'
    ).savefig(os.path.join(out_dir, f'group_{label}_cluster.png'), dpi=300); plt.close()

    table_clu = get_clusters_table(thr_clu_map, stat_threshold=thr_clu, cluster_threshold=CLUSTER_K)
    table_clu.to_csv(os.path.join(out_dir, f'group_{label}_cluster_table.csv'), index=False)

    # ----- (C) Permutation-based voxelwise FWE (max-|t|) -----
    print(f"[{label}] Permutation FWE: n_perm={N_PERM}, alpha={FWE_ALPHA}, two_sided={two_sided}")

    masker = slm.masker_ if hasattr(slm, "masker_") else NiftiMasker()
    X = masker.transform(img_paths)  # shape: (subjects, voxels)

    perm_res = _perm_fwe_signflip(
        X, two_sided=two_sided, n_perm=N_PERM, alpha=FWE_ALPHA, rng=np.random.default_rng(RNG_SEED)
    )
    t_obs   = perm_res['t_obs']
    t_crit  = perm_res['t_crit']
    p_fwe   = perm_res['p_fwe']
    thrbool = perm_res['thr_bool'].astype(float)

    t_map_img     = masker.inverse_transform(t_obs)
    p_fwe_map_img = masker.inverse_transform(p_fwe)
    thr_map_img   = masker.inverse_transform(thrbool)

    tpath   = os.path.join(out_dir, f'group_{label}_perm_tmap_p{FWE_ALPHA}.nii.gz')
    ppath   = os.path.join(out_dir, f'group_{label}_perm_voxFWE_pmap_p{FWE_ALPHA}.nii.gz')
    thrpath = os.path.join(out_dir, f'group_{label}_perm_voxFWE_p{FWE_ALPHA}.nii.gz')

    t_map_img.to_filename(tpath)
    p_fwe_map_img.to_filename(ppath)
    thr_map_img.to_filename(thrpath)

    # Plot permutation result (threshold by t_crit)
    plotting.plot_stat_map(
        t_map_img,
        threshold=t_crit,
        display_mode='z',
        cut_coords=range(-10, 70, 10),
        colorbar=True,
        title=f'{label} — Perm FWE p<{FWE_ALPHA} (t≥{t_crit:.2f})'
    ).savefig(os.path.join(out_dir, f'group_{label}_perm_voxFWE_p{FWE_ALPHA}.png'), dpi=300); plt.close()

    # Cluster table for the perm t-map at t_crit (optional)
    table_perm = get_clusters_table(t_map_img, stat_threshold=t_crit, cluster_threshold=0)
    table_perm.to_csv(os.path.join(out_dir, f'group_{label}_perm_voxFWE_p{FWE_ALPHA}_clusters.csv'), index=False)

    print(f"[{label}] Saved: Z={z_path}, FDR={thr_fdr_path}, CLU={thr_clu_path}, PERM_FWE={thrpath}")

for pattern, label, two_sided in targets:
    img_paths = sorted(glob.glob(os.path.join(data_dir, pattern)))
    run_second_level(img_paths, label, two_sided=two_sided)

print("\nDone. Group outputs in:", out_dir)
print(" - Unthresholded: group_*_zmap.nii.gz / pmap.nii.gz")
print(" - FDR-corrected maps + PNG + cluster CSV")
print(" - Cluster-thresholded maps (p<.001, k≥{}) + PNG + cluster CSV".format(CLUSTER_K))
print(" - Permutation voxelwise FWE (p<{:.3f}): t-map, p_FWE map, thresholded mask + PNG + cluster CSV".format(FWE_ALPHA))
