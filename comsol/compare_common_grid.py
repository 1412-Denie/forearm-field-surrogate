"""Compares COMSOL common-grid exports (all 112,288 grid points, the same format as the training data).

    python compare_common_grid.py --a grp19_A_commongrid.txt --cache 19 21          # run A against the data cache (group 19, ex = 21 mm): must be ~0
    python compare_common_grid.py --a grp19_A_commongrid.txt --b grp19_B_commongrid.txt   # run A against run B

Reports: complex relative L2 error of the whole field (the headline metric of the paper), the median / 95th percentile / maximum pointwise relative error,
and the same numbers on the two nerve lines (surface z = 21 mm, deep z = 14 mm, y = 0, x from -75 to 75 mm, 200 points, bilinear in y and z as in the pipeline).
Needs numpy; --cache also needs h5py and the data cache of the project.
"""
import argparse
import re
from pathlib import Path

import numpy as np

NUM = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
CPLX = re.compile(r"^(%s)([+-](?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)i$" % NUM)


def read_common(path):
    coords, vals = [], []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip() or line.lstrip().startswith("%"):
            continue
        p = line.split()
        if len(p) < 4:
            continue
        coords.append((float(p[0]), float(p[1]), float(p[2])))
        s = p[3]
        m = CPLX.match(s)
        if m:
            vals.append(complex(float(m.group(1)), float(m.group(2))))
        elif len(p) >= 5:
            vals.append(complex(float(p[3]), float(p[4])))
        else:
            vals.append(complex(np.nan, np.nan))     # NaN: point outside the solved domain
    return np.array(coords), np.array(vals)


def order(c):
    return np.lexsort((np.round(c[:, 2], 6), np.round(c[:, 1], 6), np.round(c[:, 0], 6)))


def field_metrics(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    d = a[ok] - b[ok]
    l2 = np.sqrt(np.sum(np.abs(d) ** 2) / np.sum(np.abs(b[ok]) ** 2))
    thr = max(1e-12, 0.001 * np.max(np.abs(b[ok])))
    m = np.abs(b[ok]) > thr
    rel = 100 * np.abs(d[m]) / np.abs(b[ok][m])
    return {"points compared": int(ok.sum()), "complex relative L2 error (%)": 100 * l2, "median pointwise (%)": np.median(rel), "p95 pointwise (%)": np.percentile(rel, 95),
            "max pointwise (%)": rel.max(), "mean abs error (mV)": 1e3 * np.mean(np.abs(d))}


def nerve_line(coords, v, zt, xq):
    xs = np.unique(np.round(coords[:, 0], 6)); ys = np.unique(np.round(coords[:, 1], 6)); zs = np.unique(np.round(coords[:, 2], 6))
    ix = np.searchsorted(xs, np.round(coords[:, 0], 6)); iy = np.searchsorted(ys, np.round(coords[:, 1], 6)); iz = np.searchsorted(zs, np.round(coords[:, 2], 6))
    out = []
    for part in (v.real, v.imag):
        A = np.full((len(xs), len(ys), len(zs)), np.nan); A[ix, iy, iz] = part
        k = np.searchsorted(zs, zt) - 1; wz = (zt - zs[k]) / (zs[k + 1] - zs[k]); j = np.searchsorted(ys, 0.0) - 1; wy = (0 - ys[j]) / (ys[j + 1] - ys[j])
        B = (1 - wz) * ((1 - wy) * A[:, j, k] + wy * A[:, j + 1, k]) + wz * ((1 - wy) * A[:, j, k + 1] + wy * A[:, j + 1, k + 1])
        out.append(np.interp(xq, xs, B))
    return out[0] + 1j * out[1]


def report(title, m):
    print(title)
    for k, v in m.items():
        print(f"  {k:32s} {v:.5g}" if isinstance(v, float) else f"  {k:32s} {v}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b"); ap.add_argument("--cache", nargs=2, metavar=("GROUP", "EX_MM"))
    a = ap.parse_args()
    ca, va = read_common(a.a)
    print(f"{a.a}: {len(va)} points, {int(np.isfinite(va).sum())} with a value")
    if a.cache:
        import h5py
        base = Path(__file__).parent.parent
        g, ex = int(a.cache[0]), float(a.cache[1])
        for p in (base / "new_blocks_run" / "cache_merged_50_plus_25.jld2", base / "independent_test" / "cache_groups_101_110.jld2", base / "independent_test" / "cache_groups_111_120.jld2"):
            if not p.exists():
                continue
            f = h5py.File(p, "r"); grp = f["groups"][:]; X = f["X"][:]
            rows = np.where((grp == g) & (np.abs(X[:, 9] - ex / 1000.0) < 1e-9))[0]
            if len(rows):
                cb = f["grid"][:]; y = f["Y"][rows[0]]; N = cb.shape[0]
                vb = y[:N] + 1j * y[N:]
                break
        else:
            raise SystemExit("group / ex not found in the caches")
        label = f"data cache, group {g}, ex {ex:g} mm"
    else:
        cb, vb = read_common(a.b)
        label = a.b
    oa, ob = order(ca), order(cb)
    if len(oa) != len(ob) or np.max(np.abs(ca[oa] - cb[ob])) > 1e-6:
        raise SystemExit("the two grids differ (different number of points or coordinates)")
    A, B, C = va[oa], vb[ob], ca[oa]
    report(f"whole field: {a.a} against {label}", field_metrics(A, B))
    xq = np.linspace(-0.075, 0.075, 200)
    for name, zt in (("surface line z = 21 mm", 0.021), ("deep line z = 14 mm", 0.014)):
        la, lb = nerve_line(C, A, zt, xq), nerve_line(C, B, zt, xq)
        report(name, field_metrics(la, lb))


if __name__ == "__main__":
    main()
