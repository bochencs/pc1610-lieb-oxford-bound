#!/usr/bin/env python3
"""Optimize a 1024-shell radial density for the two-particle Lieb-Oxford bound (PC-1610)."""

from pathlib import Path
import argparse
import json

import numpy as np
from scipy.optimize import minimize


TICKS = 10**12
N_SHELLS = 1024
A3 = 0.75 * (3.0 / np.pi) ** (1.0 / 3.0)


def eval_trial(r_edges, log_b, n_quad=4096):
    r0 = np.concatenate(([0.0], r_edges[:-1]))
    r1 = r_edges
    vol = r1**3 - r0**3
    b_raw = np.exp(np.clip(log_b - np.max(log_b), -45.0, 0.0))
    m_raw = b_raw * vol
    m = 2.0 * m_raw / np.sum(m_raw)
    b = m / vol
    m_before = np.concatenate(([0.0], np.cumsum(m)[:-1]))
    m_ends = np.cumsum(m)

    ir = (r1**2 - r0**2) / 2.0
    ir4 = (r1**5 - r0**5) / 5.0
    hartree = np.sum(3.0 * b * (m_before * ir + b * (ir4 - (r0**3) * ir)))
    j_val = (4.0 * np.pi / 3.0) ** (-1.0 / 3.0) * np.sum(m * np.cbrt(b))

    t = (np.arange(n_quad) + 0.5) / n_quad

    def q_of(ts):
        idx = np.clip(np.searchsorted(m_ends, ts, side="right"), 0, len(m) - 1)
        q3 = r0[idx] ** 3 + (ts - m_before[idx]) / np.maximum(m[idx], 1e-30) * vol[idx]
        return np.cbrt(np.maximum(q3, 0.0))

    pair_energy = np.mean(1.0 / (q_of(t) + q_of(2.0 - t)))
    return (hartree - pair_energy) / (A3 * j_val), m


def main():
    parser = argparse.ArgumentParser(description="Generate a 1024-shell radial density table for PC-1610.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "generated" / "shells.json",
        help="Output JSON path (default: generated/shells.json).",
    )
    args = parser.parse_args()

    u_edges = np.linspace(0.0, 1.0, N_SHELLS + 1)[1:]
    r_edges = u_edges**1.8
    r0 = np.concatenate(([0.0], r_edges[:-1]))
    r_mid = 0.5 * (r0 + r_edges)

    # Stage 1: smooth core/tail analytic basis.
    phi_1 = np.column_stack([
        r_mid**0.5, r_mid, r_mid**1.5, r_mid**2, r_mid**3, r_mid**4, r_mid**6, r_mid**8,
        np.log(r_mid + 0.005), np.log(r_mid + 0.03), np.log(r_mid + 0.15),
        1.0 / (r_mid + 0.05), 1.0 / (r_mid + 0.2), np.sqrt(np.maximum(1.0 - r_mid, 1e-12)),
        (1.0 - r_mid) ** 2, (1.0 - r_mid) ** 3,
    ])
    c0 = np.zeros(phi_1.shape[1])
    c0[1] = -8.0
    res1 = minimize(lambda c: -eval_trial(r_edges, phi_1 @ c, 4096)[0], c0, method="Powell", options={"maxiter": 400, "ftol": 1e-10})
    res2 = minimize(lambda c: -eval_trial(r_edges, phi_1 @ c, 4096)[0], res1.x, method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-6, "fatol": 1e-10})
    best_c1 = res2.x if res2.fun < res1.fun else res1.x
    base_log_b = phi_1 @ best_c1

    # Stage 2: 23-mode cosine + singular core/tail refinement at fine quadrature.
    u_mid = np.linspace(0.0, 1.0, N_SHELLS)
    phi_2 = np.column_stack(
        [np.cos(k * np.pi * u_mid) for k in range(1, 20)]
        + [np.log(r_mid + 1e-4), np.log(r_mid + 1e-3), np.sqrt(r_mid), np.sqrt(np.maximum(1.0 - r_mid, 1e-12))]
    )
    res3 = minimize(
        lambda c: -eval_trial(r_edges, base_log_b + phi_2 @ c, 16384)[0],
        np.zeros(phi_2.shape[1]),
        method="Powell",
        options={"maxiter": 200, "ftol": 1e-11},
    )
    final_val, m_best = eval_trial(r_edges, base_log_b + phi_2 @ res3.x, 16384)
    print(f"Optimized float ratio: {final_val:.10f}")

    # Quantize radii and masses to exact 10^-12 ticks.
    r_ticks = [int(round(r * TICKS)) for r in r_edges]
    r_ticks[-1] = TICKS
    for i in range(1, len(r_ticks)):
        if r_ticks[i] <= r_ticks[i - 1]:
            r_ticks[i] = r_ticks[i - 1] + 1
    m_ticks = [max(0, int(round(x * TICKS))) for x in m_best]
    m_ticks[int(np.argmax(m_ticks))] += 2 * TICKS - sum(m_ticks)

    out_path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"shells": [[r, m] for r, m in zip(r_ticks, m_ticks)]}, separators=(",", ":")),
        encoding="utf-8",
    )
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
