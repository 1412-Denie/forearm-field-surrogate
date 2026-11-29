"""Exports |V| on the two nerve lines for the groups with the thinnest and the thickest muscle (COMSOL data, configuration index 12 of the group)
to nerve_thin_thick.csv. Same extraction as make_fig3_data_overview_with_comsol.py (bilinear in y,z at y = 0, x from -75 to 75 mm, z = 21 and 14 mm)."""
import h5py, numpy as np
from pathlib import Path

HERE = Path(__file__).parent
f = h5py.File(HERE.parent.parent / "new_blocks_run" / "cache_merged_50_plus_25.jld2", "r")
X = f["X"][:]; G = f["grid"][:]; grp = f["groups"][:]; Y = f["Y"]
N = G.shape[0]
ug = np.unique(grp); P = np.array([X[np.where(grp == g)[0][0], :9] for g in ug])
xs = np.unique(np.round(G[:, 0], 6)); ys = np.unique(np.round(G[:, 1], 6)); zs = np.unique(np.round(G[:, 2], 6))
ixx = np.searchsorted(xs, np.round(G[:, 0], 6)); iy = np.searchsorted(ys, np.round(G[:, 1], 6)); izz = np.searchsorted(zs, np.round(G[:, 2], 6))


def line(v, zt, xq):
    A = np.full((len(xs), len(ys), len(zs)), np.nan); A[ixx, iy, izz] = v
    k = np.searchsorted(zs, zt) - 1; wz = (zt - zs[k]) / (zs[k + 1] - zs[k]); j = np.searchsorted(ys, 0.0) - 1; wy = (0 - ys[j]) / (ys[j + 1] - ys[j])
    B = (1 - wz) * ((1 - wy) * A[:, j, k] + wy * A[:, j + 1, k]) + wz * ((1 - wy) * A[:, j, k + 1] + wy * A[:, j + 1, k + 1])
    return np.interp(xq, xs, B)


xq = np.linspace(-0.075, 0.075, 200)
rows = ["case,group,muscle_mm,config_index,electrode_col10,x_mm,v_surface_mv,v_deep_mv"]
for case, gsel in (("thinnest", ug[np.argmin(P[:, 2])]), ("thickest", ug[np.argmax(P[:, 2])])):
    idx = np.where(grp == gsel)[0][12]
    y = Y[idx]; v = np.hypot(y[:N], y[N:])
    s = 1e3 * line(v, 0.021, xq); d = 1e3 * line(v, 0.014, xq)
    for xi, a, b in zip(xq, s, d):
        rows.append(f"{case},{gsel},{1e3 * P[list(ug).index(gsel), 2]:.3f},12,{X[idx, 9]:.6g},{1e3 * xi:.4f},{a:.5f},{b:.5f}")
    print(case, "group", gsel, "muscle", round(1e3 * P[list(ug).index(gsel), 2], 2), "mm, electrode input", X[idx, 9], "peak surface", round(s.max(), 1), "deep", round(d.max(), 1))
(HERE / "nerve_thin_thick.csv").write_text("\n".join(rows) + "\n")
