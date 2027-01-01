"""Otomatisasi dan validasi tanpa GUI.

    python -m geofem.validation run proyek.json hasil.json
    python -m geofem.validation compare hasil.json referensi.json [--tol 0.10]

Berkas referensi (JSON) dibuat sendiri oleh pengguna, misalnya dari hasil program lain yang
diambil lewat API/skrip resmi program tersebut:
    {"footing_settlement_mm": 14.0, "SF": 1.2, "curve": [[q_kPa, settlement_mm], ...]}
Semua kunci opsional; hanya kunci yang ada yang dibandingkan.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def run_project(project_path, out_path=None, log=print):
    from .mesher import generate_mesh
    from .project import Project
    from .solver import run_analysis

    p = Project.load(project_path)
    err = p.validate()
    if err:
        raise ValueError("\n".join(err))
    res = run_analysis(p, generate_mesh(p), log=log)
    load = res.phase("Load")
    out = {"project": p.name, "footing_settlement_mm": res.footing_settlement * 1000,
           "max_settlement_mm": res.max_settlement * 1000, "SF": res.safety_factor,
           "load_fraction": load.load_fraction,
           "curve": [[q, s * 1000] for q, s in load.curve]}
    if out_path:
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
    return out


def compare(ours: dict, ref: dict, tol=0.10):
    """Relative differences per quantity; returns list of (name, ours, ref, rel_diff, ok).

    Every reference value gets a row. One that cannot be compared (missing result, or load outside
    the computed curve) has ours = rel_diff = NaN and ok = False.
    """
    nan = float("nan")
    rows = []
    for key in ("footing_settlement_mm", "max_settlement_mm", "SF"):
        if ref.get(key) is None:
            continue
        if ours.get(key) is None:
            rows.append((key, nan, ref[key], nan, False))
        else:
            d = abs(ours[key] - ref[key]) / max(abs(ref[key]), 1e-12)
            rows.append((key, ours[key], ref[key], d, d <= tol))
    if ref.get("curve"):
        c = np.array(ours.get("curve") or [[nan, nan]], float)
        eps = 1e-6 * abs(c[-1, 0])   # rounding at the ends of the curve
        for q, s_ref in ref["curve"]:
            name = f"penurunan @ q={q:g} kPa"
            if c[0, 0] - eps <= q <= c[-1, 0] + eps:
                s = float(np.interp(q, c[:, 0], c[:, 1]))
                d = abs(s - s_ref) / max(abs(s_ref), 1e-12)
                rows.append((name, s, s_ref, d, d <= tol))
            else:
                rows.append((name, nan, s_ref, nan, False))
    return rows


def status(row):
    """Status text of one compare() row."""
    return "OK" if row[4] else "TIDAK DIBANDINGKAN" if np.isnan(row[3]) else "BEDA"


def main(argv=None):
    ap = argparse.ArgumentParser(description="GeoFEM 3D - otomatisasi dan validasi")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="hitung proyek tanpa GUI")
    r.add_argument("project")
    r.add_argument("out")
    c = sub.add_parser("compare", help="bandingkan hasil dengan referensi")
    c.add_argument("ours")
    c.add_argument("ref")
    c.add_argument("--tol", type=float, default=0.10)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run_project(a.project, a.out)
        return 0
    with open(a.ours, encoding="utf-8") as fh:
        ours = json.load(fh)
    with open(a.ref, encoding="utf-8") as fh:
        ref = json.load(fh)
    rows = compare(ours, ref, a.tol)
    for row in rows:
        name, o, rf, d, _ = row
        print(f"{name:32s} GeoFEM={o:10.4g}  referensi={rf:10.4g}  selisih={d * 100:6.1f} %  "
              f"{status(row)}")
    return 0 if rows and all(r[4] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
