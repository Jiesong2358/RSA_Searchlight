# --- SUBJECT-LEVEL MULTIPLE-REGRESSION RSA (12×12) with TASK RDM (β_task) ---
# Predictors: allocentric, egocentric, distance, task
# Requires: pip install rsatoolbox nibabel nilearn numpy pandas matplotlib seaborn

import os, glob, re, numpy as np, pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
import seaborn as sns
from nilearn.image import new_img_like
from nilearn import plotting
import matplotlib.colors as mcolors
from rsatoolbox.util.searchlight import get_volume_searchlight, get_searchlight_RDMs
plt.rcParams['font.family'] = 'Arial'

plt.rcParams.update({
    "font.size": 20,          
    "axes.titlesize": 24,    
    "axes.labelsize": 20,     
    "xtick.labelsize": 20,    
    "ytick.labelsize": 20,    
    "legend.fontsize": 20,    
})

base_dir = r'S:\GVuilleumier\GVuilleumier\groups\jies\Spatial_Navigation\Final_data'
data_dir = os.path.join(base_dir, 'GLM', 'Inter_RSA_16cons')   # sub-*/condition maps
out_dir  = os.path.join(data_dir, 'both_regression_RSA_searchlight_noROUTE')
os.makedirs(out_dir, exist_ok=True)

# gm_mask_path = r"S:\...\tpl-MNI152NLin2009cAsym_res-01_desc-brain_mask.nii.gz"
gm_mask_path = None

labels_rep = ['rep_int11','rep_int22','car1','car2','rep_int13','rep_int23']
labels_ret = ['ret_int11','ret_int22','phone1','phone2','ret_int13','ret_int23']
label_names = labels_rep + labels_ret

# Overwrite with pretty labels
rep_map = {
    'rep_int11': 'rep_M_1',
    'rep_int22': 'rep_S_2',
    'car1':      'rep_L_1',
    'car2':      'rep_L_2',
    'rep_int13': 'rep_M_3',
    'rep_int23': 'rep_S_3',
}
ret_map = {
    'ret_int11': 'ret_M_1',
    'ret_int22': 'ret_S_2',
    'phone1':    'ret_L_1',
    'phone2':    'ret_L_2',
    'ret_int13': 'ret_M_3',
    'ret_int23': 'ret_S_3',
}
label_pretty_map = {**rep_map, **ret_map}
label_pretty_names = [label_pretty_map.get(l, l) for l in label_names]

n_cond = len(label_names)  # 12

rdm_allo_6 = np.array([
    [0,0,1,1,1,1],
    [0,0,1,1,1,1],
    [1,1,0,1,1,1],
    [1,1,1,0,1,1],
    [1,1,1,1,0,1],
    [1,1,1,1,1,0],
], dtype=float)

rdm_ego_6 = np.array([
    [0,1,1,1,1,1],
    [1,0,1,1,1,1],
    [1,1,0,0,0,0],
    [1,1,0,0,0,0],
    [1,1,0,0,0,0],
    [1,1,0,0,0,0],
], dtype=float)

rdm_distance_6 = np.array([
    [0,1,0,1,1,1],
    [1,0,1,0,1,1],
    [0,1,0,1,1,1],
    [1,0,1,0,1,1],
    [1,1,1,1,0,0],
    [1,1,1,1,0,0],
], dtype=float)

def expand_to_12(M6):
    return np.block([[M6, M6],
                     [M6, M6]])

rdm_allo_12     = expand_to_12(rdm_allo_6)
rdm_ego_12      = expand_to_12(rdm_ego_6)
rdm_distance_12 = expand_to_12(rdm_distance_6)

# Task RDM: cross-task=1, within-task=0
task_vec = np.array([0]*6 + [1]*6)  # 0=repetition, 1=retracing
rdm_task = (task_vec[:,None] != task_vec[None,:]).astype(float)
np.fill_diagonal(rdm_task, 0.0)

def triu_vec(mat):
    r, c = np.triu_indices(mat.shape[0], 1)
    return mat[r, c].astype(float), (r, c)

def zscore(v):
    v = v.astype(float)
    mu, sd = v.mean(), v.std()
    return (v - mu) / (sd + 1e-12)

def zscore_cols(X):
    mu = X.mean(0, keepdims=True)
    sd = X.std(0, keepdims=True) + 1e-12
    return (X - mu) / sd

def fit_regression(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - ss_res / (ss_tot + 1e-12)
    return beta, r2

def unique_r2(y, X, r2_full):
    p = X.shape[1]
    dR2 = np.zeros(p)
    for j in range(p):
        Xj = np.delete(X, j, axis=1)
        _, r2_j = fit_regression(y, Xj)
        dR2[j] = r2_full - r2_j
    return dR2

def vif_scores(X):
    p = X.shape[1]
    v = np.zeros(p)
    for j in range(p):
        xj = X[:, j]
        Xr = np.delete(X, j, axis=1)
        bj, *_ = np.linalg.lstsq(Xr, xj, rcond=None)
        xj_hat = Xr @ bj
        r2 = 1.0 - np.sum((xj - xj_hat)**2)/np.sum((xj - xj.mean())**2)
        v[j] = 1.0 / max(1e-12, (1.0 - r2))
    return v

def sort_z_maps_strict(paths, label_order):
    picked, unused = [], set(paths)
    for lab in label_order:
        pat = re.compile(rf'(?i)(^|[_\-]){re.escape(lab)}([_\-\.]|$)')
        hits = [p for p in unused if pat.search(os.path.basename(p))]
        if len(hits) != 1:
            raise ValueError(f"Expected 1 file for '{lab}', found {len(hits)}: {hits}")
        p = hits[0]; picked.append(p); unused.remove(p)
    return picked

def write_map_like(template_img, mask, voxel_indices, values, out_path):
    x, y, z = mask.shape
    vol = np.zeros(x*y*z, dtype=float)
    vol[voxel_indices] = values
    vol = vol.reshape((x, y, z))
    nib.save(new_img_like(template_img, vol), out_path)

def RDM_cmap(direction=1):
    cs = ['blue','turquoise','gray','red','yellow'] if direction==1 else ['yellow','red','gray','turquoise','blue']
    return mcolors.LinearSegmentedColormap.from_list("", cs)

mats12 = [rdm_allo_12, rdm_ego_12, rdm_distance_12, rdm_task]
for M in mats12:
    assert M.shape == (n_cond, n_cond)
    assert np.allclose(M, M.T)
    assert np.allclose(np.diag(M), 0)

model_dir = os.path.join(out_dir, 'model_RDMs_noROUTE'); os.makedirs(model_dir, exist_ok=True)
for name, M in zip(['allo','ego','distance','task'], mats12):
    plt.figure(figsize=(10,9))
    plt.imshow(M, cmap='viridis', interpolation='nearest')
    plt.xticks([]); plt.yticks([])  # unclutter figure
    plt.tight_layout()
    plt.savefig(os.path.join(model_dir, f'model_RDM_{name}.png'), dpi=300); plt.close()

# ========= Additional half-matrix plots (lower triangle, no diagonal) =========
import seaborn as sns

def plot_lower_rdm(M, labels=None, title="", out_path=None, cmap="viridis", vmin=None, vmax=None):
    # mask upper triangle + diagonal
    mask = np.triu(np.ones_like(M, dtype=bool), k=0)
    plt.figure(figsize=(7,6))
    ax = sns.heatmap(M, mask=mask, cmap=cmap, vmin=vmin, vmax=vmax,
                     square=True, cbar=True,
                     xticklabels=labels, yticklabels=labels)
    if labels is not None:
        ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
        ax.set_yticklabels(labels, rotation=0, fontsize=8)
    ax.set_title(title)
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=300)
    plt.close()

# loop over model RDMs again for lower-triangle plots
for name, M in zip(['allo','ego','distance','task'], mats12):
    plot_lower_rdm(M, labels=label_pretty_names, 
                   title=f"RDM {name} (lower triangle)", 
                   out_path=os.path.join(model_dir, f'model_RDM_{name}_lower.png'))



v_allo, _      = triu_vec(rdm_allo_12)
v_ego,  _      = triu_vec(rdm_ego_12)
v_distance, _  = triu_vec(rdm_distance_12)
v_task,   _    = triu_vec(rdm_task)

X = np.column_stack([v_allo, v_ego, v_distance, v_task])
X = zscore_cols(X)
pred_names = ['allo','ego','distance','task']
n_pred = X.shape[1]  # FIX: drive shapes from X

pred_corr = pd.DataFrame(X, columns=pred_names).corr()
pred_corr.to_csv(os.path.join(model_dir, 'predictor_correlations.csv'))
pd.Series(vif_scores(X), index=pred_names).to_csv(os.path.join(model_dir, 'predictor_VIFs.csv'))
plt.figure(figsize=(4,3)); sns.heatmap(pred_corr, annot=True, vmin=-1, vmax=1, square=True, cmap='vlag')
plt.title('Predictor correlations'); plt.tight_layout()
plt.savefig(os.path.join(model_dir, 'predictor_correlations.png'), dpi=300); plt.close()

# ========= Subject loop =========
subs = sorted(glob.glob(os.path.join(data_dir, 'sub-*')))
if not subs: raise RuntimeError("No sub-* folders found in data_dir")

group_r2 = []
group_beta = {k: [] for k in pred_names}
group_uniq = {k: [] for k in pred_names}
template_img, last_mask, last_vox_idx = None, None, None

for subdir in subs:
    print(f"\n=== {os.path.basename(subdir)} ===")
    zmap_paths = sorted(glob.glob(os.path.join(subdir, '*_z_map.nii.gz')))
    zmap_paths = sort_z_maps_strict(zmap_paths, label_names)

    mapping = {lab: os.path.basename(p) for lab, p in zip(label_names, zmap_paths)}
    print("File order check:", mapping)
    pd.Series(mapping).to_csv(os.path.join(out_dir, f"{os.path.basename(subdir)}_file_order.csv"))

    imgs = [nib.load(p) for p in zmap_paths]
    tmp_img = imgs[0]
    if template_img is None: template_img = tmp_img

    dat = np.stack([img.get_fdata() for img in imgs], axis=0)

    # Mask
    if gm_mask_path is not None:
        mask = nib.load(gm_mask_path).get_fdata().astype(bool)
    else:
        mask = ~(dat[0] == 0)
    last_mask = mask

    centers, neighbors = get_volume_searchlight(mask=mask, radius=5, threshold=0.5)

    # (n_cond, n_vox) z-score per voxel
    data_2d = dat.reshape((n_cond, -1)).astype(float)
    data_2d -= data_2d.mean(axis=0, keepdims=True)
    data_2d /= (data_2d.std(axis=0, keepdims=True) + 1e-12)
    data_2d = np.nan_to_num(data_2d)

    SL = get_searchlight_RDMs(data_2d, centers, neighbors, events=np.array(label_names), method='correlation')
    mats_sl = SL.get_matrices()
    n_spheres = mats_sl.shape[0]
    r_idx, c_idx = np.triu_indices(n_cond, 1)

    qa_dir = os.path.join(out_dir, 'QA_neural_RDMs'); os.makedirs(qa_dir, exist_ok=True)
    mid = n_spheres // 2
    plt.figure(figsize=(5,4)); plt.imshow(mats_sl[mid], cmap='viridis', interpolation='nearest'); plt.colorbar()
    plt.xticks(range(n_cond), label_names, rotation=45, ha='right'); plt.yticks(range(n_cond), label_names)
    plt.title(f'Neural RDM (sphere {mid}) — {os.path.basename(subdir)}')
    plt.tight_layout(); plt.savefig(os.path.join(qa_dir, f'{os.path.basename(subdir)}_neural_RDM_mid.png'), dpi=300); plt.close()

    betas = np.zeros((n_spheres, n_pred))
    r2    = np.zeros(n_spheres)
    uniq  = np.zeros((n_spheres, n_pred))

    for k in range(n_spheres):
        y = mats_sl[k][r_idx, c_idx]
        y = zscore(y)
        b, r2_full = fit_regression(y, X)
        assert b.shape[0] == n_pred, f"Beta length {b.shape[0]} != n_pred {n_pred}"  # guard
        betas[k, :] = b
        r2[k]       = r2_full
        uniq[k, :]  = unique_r2(y, X, r2_full)

    voxel_idx = list(SL.rdm_descriptors['voxel_index'])
    last_vox_idx = voxel_idx
    sub = os.path.basename(subdir)

    def w(vals, name): write_map_like(tmp_img, mask, voxel_idx, vals, os.path.join(out_dir, f'{sub}_{name}.nii.gz'))
    w(r2, 'R2')
    for i, nm in enumerate(pred_names): w(betas[:, i], f'beta_{nm}')
    for i, nm in enumerate(pred_names): w(uniq[:, i],  f'uniqR2_{nm}')

    sub_plot_dir = os.path.join(out_dir, 'subject_plots', sub); os.makedirs(sub_plot_dir, exist_ok=True)
    def make_img(vals):
        x,y,z = last_mask.shape
        vol = np.zeros(x*y*z); vol[voxel_idx] = vals; return new_img_like(tmp_img, vol.reshape((x,y,z)))
    def qplot(vals, title, fname, two_sided=False):
        img = make_img(vals)
        if two_sided:
            thr  = np.nanpercentile(np.abs(vals), 97.5)
            vmax = np.nanpercentile(np.abs(vals), 99.5)
            disp = plotting.plot_stat_map(img, display_mode='z', cut_coords=range(-20,40,5),
                                          threshold=thr, vmax=vmax, cmap='coolwarm', colorbar=True, title=title)
        else:
            thr = np.nanpercentile(vals, 95)
            disp = plotting.plot_stat_map(img, display_mode='z', cut_coords=range(-20,40,5),
                                          threshold=thr, cmap=RDM_cmap(), colorbar=True, title=title)
        disp.savefig(os.path.join(sub_plot_dir, fname), dpi=300); plt.close()
    for i, nm in enumerate(pred_names): qplot(betas[:, i], f'{sub} — β {nm}',    f'{sub}_beta_{nm}.png', two_sided=True)
    for i, nm in enumerate(pred_names): qplot(uniq[:, i],  f'{sub} — ΔR² {nm}',  f'{sub}_uniqR2_{nm}.png')
    qplot(r2, f'{sub} — total R²', f'{sub}_R2.png')

    plt.figure(); plt.hist(r2, bins=60); plt.title(f'{sub} — R² dist'); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'{sub}_R2_hist.png')); plt.close()

    # Collect for group
    group_r2.append(r2)
    for i, nm in enumerate(pred_names):
        group_beta[nm].append(betas[:, i])
        group_uniq[nm].append(uniq[:, i])

from nilearn.image import resample_to_img

tem = r"S:\GVuilleumier\GVuilleumier\groups\jies\Spatial_Navigation\Final_data\Atlas\tpl-MNI152NLin2009cAsym_res-01_desc-brain_T1w.nii.gz"
template_group_img = nib.load(tem)
brain_mask = (template_group_img.get_fdata() != 0)
mask_flat = brain_mask.ravel()
Xdim, Ydim, Zdim = brain_mask.shape  

def _stack_subject_maps(pattern_glob):
    """Load all subject maps matching glob, resample to template, return 2D array (n_subs, X*Y*Z) with NaNs outside mask."""
    paths = sorted(glob.glob(pattern_glob))
    if not paths:
        print(f"[WARN] No files matched: {pattern_glob}")
        return None, []
    mats = []
    kept = []
    for p in paths:
        try:
            img = nib.load(p)
            # Resample to the group template grid
            img_rs = resample_to_img(img, template_group_img, interpolation='continuous')
            dat = img_rs.get_fdata().astype(float)
            # Put NaN outside mask to exclude from nanmean
            vec = dat.ravel()
            vec[~mask_flat] = np.nan
            mats.append(vec)
            kept.append(p)
        except Exception as e:
            print(f"[SKIP] {os.path.basename(p)}: {e}")
    if not mats:
        return None, []
    return np.vstack(mats), kept

def _save_group_mean(vec_mean, out_name, two_sided=False, is_beta=False):
    vol = np.zeros(Xdim*Ydim*Zdim, dtype=float)
    ok = ~np.isnan(vec_mean)
    vol[ok] = vec_mean[ok]
    vol = vol.reshape((Xdim, Ydim, Zdim))
    out_img = new_img_like(template_group_img, vol)
    nib.save(out_img, os.path.join(out_dir, f"group_mean_{out_name}.nii.gz"))

    # Plot
    finite_vals = vec_mean[np.isfinite(vec_mean)]
    if finite_vals.size == 0:
        print(f"[WARN] No finite voxels to plot for {out_name}.")
        return
    thr = (np.nanpercentile(np.abs(finite_vals), 97.5) if (two_sided or is_beta)
           else np.nanpercentile(finite_vals, 95))
    disp = plotting.plot_stat_map(
        out_img, colorbar=True, display_mode='z', cut_coords=range(-20, 40, 5),
        threshold=thr, title=f"Group mean {out_name}",
        cmap='coolwarm' if (two_sided or is_beta) else RDM_cmap()
    )
    disp.savefig(os.path.join(out_dir, f"group_mean_{out_name}_plot.png"), dpi=300)
    plt.close()

# ---- R2 ----
# NOTE: the earlier pattern with double underscore often won't match; use the clean pattern directly.
M, files = _stack_subject_maps(os.path.join(out_dir, "sub-*_R2.nii.gz"))
if M is not None:
    mean_vec = np.nanmean(M, axis=0)
    _save_group_mean(mean_vec, "R2", two_sided=False)

# ---- Betas and ΔR² ----
for nm in pred_names:
    # β maps
    M, _ = _stack_subject_maps(os.path.join(out_dir, f"sub-*_beta_{nm}.nii.gz"))
    if M is not None:
        mean_vec = np.nanmean(M, axis=0)
        _save_group_mean(mean_vec, f"beta_{nm}", two_sided=True, is_beta=True)

    # uniqR2 maps
    M, _ = _stack_subject_maps(os.path.join(out_dir, f"sub-*_uniqR2_{nm}.nii.gz"))
    if M is not None:
        mean_vec = np.nanmean(M, axis=0)
        _save_group_mean(mean_vec, f"uniqR2_{nm}", two_sided=False)

print("\nDone (group-level via resampled subject maps). Outputs in:", out_dir)
