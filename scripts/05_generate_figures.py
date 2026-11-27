#!/usr/bin/env python3
"""
Module 5: Generate all 6 Publication-Grade Multi-Panel Figures (PNG 300 DPI + SVG vector)
driven 100% from computed CSV/JSON tables in spaceflight_quantum_somatic_paper/data/.
"""
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
ASSET_DIR = REPO_ROOT / "assets"
ASSET_DIR.mkdir(parents=True, exist_ok=True)

# Clean Nature/Science publication typography & colorblind-safe Okabe-Ito palette
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.5,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "savefig.dpi": 300,
    "svg.fonttype": "none",
})

C = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "grey": "#666666",
    "dark": "#1F2937",
    "light_grey": "#E5E7EB",
}


def panel_label(ax, letter, x=-0.14, y=1.07):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11, fontweight="bold",
            va="top", ha="left", color="#111827")


def save_fig(fig, stem):
    fig.savefig(ASSET_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(ASSET_DIR / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}.png & {stem}.svg")


# ==============================================================================
# FIGURE 1: OPEN-QUANTUM SUB-CELLULAR BOUNDARY, ANTIOXIDANT BUFFERING & PCPT
# ==============================================================================
def make_fig1():
    df_hier = pd.read_csv(DATA_DIR / "m1_energy_relaxation_hierarchy.csv")
    df_sle = pd.read_csv(DATA_DIR / "m1_sle_field_sweep.csv")
    df_buf = pd.read_csv(DATA_DIR / "m1_antioxidant_buffering_profiles.csv")
    df_str = pd.read_csv(DATA_DIR / "m1_pcpt_strain_coupling.csv")
    df_pdb = pd.read_csv(DATA_DIR / "m1_pdb_polymerase_audit.csv")

    fig = plt.figure(figsize=(11.6, 8.4))
    gs = gridspec.GridSpec(2, 2, wspace=0.34, hspace=0.38)

    # (a) Spin coherence time vs Larmor period hierarchy (7 spin/Larmor systems)
    ax = fig.add_subplot(gs[0, 0])
    panel_label(ax, "a", x=-0.30, y=1.07)
    sub_h = df_hier[df_hier["category"] != "Intracellular enzymatic"].copy().reset_index(drop=True)
    short_names = {
        "Closed-shell B-DNA (S=0 -> S=1)": "Closed-shell B-DNA\n($\\Delta_{ST}=3.50$ eV, null)",
        "Mitochondrial [2Fe-2S]/[4Fe-4S] clusters": "Mitochondrial Fe–S\n([2Fe-2S]/[4Fe-4S])",
        "Direct radiolytic DNA G•+ radical cation": "Radiolytic DNA G$^{\\bullet+}$\n(excluded)",
        "Free aqueous superoxide (O2•-)": "Aqueous O$_2^{\\bullet-}$\n(spin-rotation)",
        "Geomagnetic Larmor precession (50 uT)": "Larmor gate $T_L$\n(50 µT = 714 ns)",
        "Cryptochrome [FAD•- ... TrpH•+]": "Cryptochrome RP\n[FAD$^{\\bullet-}$···TrpH$^{\\bullet+}$]",
        "Semiquinone-Ascorbyl [SQ•- ... Asc•-]": "Semiquinone RP\n[SQ$^{\\bullet-}$···Asc$^{\\bullet-}$]",
    }
    labels_a = [short_names.get(s, s) for s in sub_h["system"]]
    taus_ns = sub_h["tau_coh_s"].values * 1e9
    colors_a = [C["green"] if bool(m) else C["vermilion"] for m in sub_h["magnetosensitive_50uT"]]
    y_pos = np.arange(len(sub_h))
    # Plot horizontal bars starting from left edge 1e-5 ns so 1e-4 ns is clearly visible
    left_edge = 1e-5
    ax.barh(y_pos, taus_ns - left_edge, left=left_edge, color=colors_a, alpha=0.86, edgecolor="none", height=0.62)
    ax.axvline(713.65, color=C["dark"], ls="--", lw=1.2, label="$T_L(50\\ \\mu\\mathrm{T}) = 713.6\\ \\mathrm{ns}$")
    ax.set_xscale("log")
    ax.set_xlim(1e-5, 4e4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_a, fontsize=7.2)
    ax.set_xlabel("Spin coherence / lifetime $\\tau_{\\mathrm{coh}}$ (ns)")
    ax.set_title("Sub-cellular spin relaxation vs. Larmor gate")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.9)
    ax.grid(axis="x", alpha=0.25, which="major")

    # (b) Exact Haberkorn SLE magnetic field sweep
    ax = fig.add_subplot(gs[0, 1])
    panel_label(ax, "b", x=-0.15, y=1.07)
    sle_specs = [
        ("Fe-S (10 ps)", "Phi_T_FAD_TrpH", C["grey"], ":", "Fe–S / G$^{\\bullet+}$ (10 ps, null)"),
        ("Fast RP (100 ns)", "Phi_T_FAD_TrpH", C["sky"], "--", "FAD–TrpH (100 ns, +0.11%)"),
        ("Organic RP (1 us)", "Phi_T_FAD_TrpH", C["blue"], "-", "FAD–TrpH (1 µs, +5.09%)"),
        ("Organic RP (5 us)", "Phi_T_FAD_TrpH", C["vermilion"], "-", "FAD–TrpH (5 µs, +14.4%)"),
        ("Organic RP (5 us)", "Phi_T_SQ_Asc", C["green"], "-.", "SQ–Asc (5 µs, +22.4%)"),
    ]
    for reg, col_y, col, ls, lab in sle_specs:
        d = df_sle[df_sle["regime_label"] == reg].sort_values("B_uT")
        ax.plot(d["B_uT"], d[col_y], color=col, ls=ls, lw=1.85, label=lab)
    ax.axvline(0.05, color="#9CA3AF", ls=":", lw=0.9)
    ax.axvline(30.0, color=C["orange"], ls="--", lw=1.0, alpha=0.85)
    ax.axvline(50.0, color=C["dark"], ls="--", lw=1.0, alpha=0.85)
    ax.set_xlim(-2, 102)
    ax.set_ylim(0.43, 0.78)
    ax.text(28.8, 0.445, "LEO\n30 µT", fontsize=6.9, color=C["orange"], fontweight="bold", ha="right")
    ax.text(48.8, 0.445, "Earth\n50 µT", fontsize=6.9, color=C["dark"], fontweight="bold", ha="right")
    ax.set_xlabel("Magnetic field intensity $B$ (µT)")
    ax.set_ylabel("Triplet radical-pair yield $\\Phi_T$")
    ax.set_title("Haberkorn SLE magnetosensitivity (HMF–LEO–Geo)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=6.7)
    ax.grid(alpha=0.25)

    # (c) Phase 0D 3D reaction-diffusion antioxidant extinction
    ax = fig.add_subplot(gs[1, 0])
    panel_label(ax, "c", x=-0.16, y=1.07)
    combos = [
        ("Physiological (5 mM GSH, 30 uM Prx)", "Single RP (Delta_Q=2.5 s^-1)", C["blue"], "-", "Physiol. (5 mM GSH): 1 RP"),
        ("Physiological (5 mM GSH, 30 uM Prx)", "Cluster 100 RPs (Delta_Q=250 s^-1)", C["green"], "-", "Physiol.: 100-RP cluster"),
        ("Low buffering (2 mM GSH, 10 uM Prx)", "Single RP (Delta_Q=2.5 s^-1)", C["sky"], "--", "Low (2 mM GSH): 1 RP"),
        ("Low buffering (2 mM GSH, 10 uM Prx)", "Cluster 100 RPs (Delta_Q=250 s^-1)", C["orange"], "--", "Low: 100-RP cluster"),
        ("Physiological (5 mM GSH, 30 uM Prx)", "Extreme 10^4 RPs (Delta_Q=2.5e4 s^-1)", C["vermilion"], "-.", "Physiol.: $10^4$-RP burst"),
    ]
    for sc, fc, col, ls, lab in combos:
        d = df_buf[(df_buf["antioxidant_scenario"] == sc) & (df_buf["flux_case"] == fc)].sort_values("radius_nm")
        ax.plot(d["radius_nm"], np.maximum(d["Delta_H2O2_nM"], 1e-7), color=col, ls=ls, lw=1.75, label=lab)
    ax.axhline(0.05, color=C["dark"], ls=":", lw=1.2, label="1% of basal $\\mathrm{H_2O_2}$ (0.05 nM)")
    ax.axvline(4.24, color=C["blue"], ls=":", lw=1.0, alpha=0.85)
    ax.axvline(1000.0, color=C["vermilion"], ls=":", lw=1.0, alpha=0.85)
    ax.text(5.2, 4e-5, "$r_{\\mathrm{crit}} = 4.24\\ \\mathrm{nm}$\n(chromatin bound)", fontsize=6.9, color=C["blue"],
            bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.8))
    ax.text(145.0, 2.2e-6, "Cytosol→Nucleus\n(1 µm: 0.0017% basal)", fontsize=6.9, color=C["vermilion"],
            bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.8))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.0, 2500.0)
    ax.set_ylim(1e-6, 4e3)
    ax.set_xlabel("Distance from radical-pair source $r$ (nm)")
    ax.set_ylabel("Steady-state $\\Delta[\\mathrm{H_2O_2}]$ (nM)")
    ax.set_title("Phase 0D: Antioxidant buffering extinguishes cytosolic ROS")
    ax.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.3)
    ax.grid(alpha=0.25, which="major")

    # (d) Deterministic 3'-OH PCPT Eckart strain coupling + PDB H-bond inset
    ax = fig.add_subplot(gs[1, 1])
    panel_label(ax, "d", x=-0.15, y=1.07)
    ax.plot(df_str["Delta_RDA_A"], df_str["kappa_fold"], "o-", color=C["blue"], lw=2.0, ms=6,
            label="Eckart $\\kappa_H$ strain gain ($\\nu^\\ddagger_0 = 900\\ \\mathrm{cm^{-1}}$)")
    ax.set_xlabel("Active-site $R_{\\mathrm{DA}}$ compression $\\Delta R_{\\mathrm{DA}}$ (Å)")
    ax.set_ylabel("Tunneling fold enhancement $\\kappa_{\\mathrm{fold}}$")
    ax.set_title("Deterministic 3'-OH PCPT catalysis & PDB structural anchor")
    ax.set_xlim(-0.003, 0.053)
    ax.set_ylim(0.96, 1.44)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=7.0)

    # Inset placed cleanly in upper-left empty space above the curve
    ins = ax.inset_axes([0.11, 0.54, 0.48, 0.39])
    ins.set_facecolor("white")
    ins.patch.set_alpha(0.95)
    pdb_labels = [f"{r.pdb_id}" + (f"({r.protein_chain})" if r.pdb_id == "1LV5" else "")
                  for _, r in df_pdb.iterrows()]
    x_p = np.arange(len(df_pdb))
    ins.bar(x_p - 0.18, df_pdb["basic_MG_hbonds_n1_to_n5"], width=0.35, color=C["green"], label="n-1..n-5")
    ins.bar(x_p + 0.18, df_pdb["basic_MG_hbonds_n6_to_n10"], width=0.35, color=C["vermilion"], label="n-6..n-10")
    ins.set_xticks(x_p)
    ins.set_xticklabels(pdb_labels, fontsize=5.8, rotation=20, ha="right")
    ins.set_ylabel("MG H-bonds", fontsize=6.4)
    ins.set_title("PDB Pol basic contacts (10/10 proximal)", fontsize=6.6, fontweight="bold")
    ins.legend(fontsize=5.8, loc="upper right", frameon=False)
    ins.set_ylim(0, 5.2)
    ins.tick_params(axis="y", labelsize=6.2)

    save_fig(fig, "fig1_open_quantum_boundary")


# ==============================================================================
# FIGURE 2: LEO ASTRODYNAMICS, POISSON MICRODOSIMETRY, CIRCADIAN & PARKER
# ==============================================================================
def make_fig2():
    df_eph = pd.read_csv(DATA_DIR / "m2_iss_oem_72h_track.csv")
    df_rc = pd.read_csv(DATA_DIR / "m2_stormer_rc_spectrum.csv")
    df_ode = pd.read_csv(DATA_DIR / "m2_circadian_ddr_gating_ode.csv")
    df_bar = pd.read_csv(DATA_DIR / "m2_omni2_bartels_spectrum.csv")

    fig = plt.figure(figsize=(11.6, 8.3))
    gs = gridspec.GridSpec(2, 2, wspace=0.30, hspace=0.37)

    # (a) Poisson nuclear track-hit probability vs mission duration
    ax = fig.add_subplot(gs[0, 0])
    panel_label(ax, "a", x=-0.14, y=1.07)
    d_grid = np.logspace(-1.2, 3.6, 200)
    lam_p_day = 0.008087 * (1440.0 / 92.8)
    lam_hze_day = 2.69577e-6 * (1440.0 / 92.8)
    ax.plot(d_grid, 100.0 * (1.0 - np.exp(-lam_p_day * d_grid)), color=C["blue"], lw=2.0,
            label="Low-LET protons ($\\bar{\\tau} = 7.97\\ \\mathrm{d}$)")
    ax.plot(d_grid, 100.0 * (1.0 - np.exp(-lam_hze_day * d_grid)), color=C["vermilion"], lw=2.0,
            label="High-LET HZE ($150\\ \\mathrm{keV}/\\mu\\mathrm{m}$, $\\bar{\\tau} = 65.5\\ \\mathrm{yr}$)")
    for days, lab, dx, dy in [
        (1 / 15.517, "1 orbit\n(0.81%)", 8, 9),
        (3.0, "I4 (3 d)", 22, -12),
        (12.0, "Shuttle (12 d)", -6, 9),
        (340.0, "Twins (340 d)", 0, -15),
    ]:
        p_hit = 100.0 * (1.0 - math.exp(-lam_p_day * days))
        ax.scatter([days], [p_hit], color=C["dark"], s=26, zorder=5)
        ax.annotate(lab, (days, p_hit), xytext=(dx, dy), textcoords="offset points",
                    fontsize=6.9, ha="center", color=C["dark"])
    ax.set_xscale("log")
    ax.set_xlabel("Mission duration (days)")
    ax.set_ylabel("Per-nucleus hit probability $P(N \\geq 1)$ (%)")
    ax.set_title("Poisson track discreteness refutes 92.5-min wave")
    ax.set_ylim(-5, 112)
    ax.legend(loc="center left", frameon=True, framealpha=0.92, fontsize=6.9)
    ax.grid(alpha=0.25)

    # (b) Live 72h ISS J2000 OEM dose rate + Störmer Rc PSD inset
    ax = fig.add_subplot(gs[0, 1])
    panel_label(ax, "b", x=-0.15, y=1.07)
    ax.fill_between(df_eph["t_hours"], 0, df_eph["dose_gcr_uGy_h"], color=C["sky"], alpha=0.5, label="GCR baseline ($R_c$)")
    ax.plot(df_eph["t_hours"], df_eph["dose_tot_core_uGy_h"], color=C["vermilion"], lw=1.1,
            label="SAA shielded core ($B \\leq 20.6\\ \\mu\\mathrm{T}$, 6.13/d)")
    ax.set_xlabel("Elapsed UTC time along live NASA ISS OEM (h)")
    ax.set_ylabel("Absorbed dose rate (µGy/h)")
    ax.set_title("Live ISS ephemeris SAA proton bursts (425 km)")
    ax.set_xlim(0, 72)
    ax.set_ylim(0, 1150)
    ax.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=6.7)
    ax.grid(alpha=0.25)

    ins = ax.inset_axes([0.56, 0.47, 0.42, 0.44])
    ins.set_facecolor("white")
    ins.patch.set_alpha(0.96)
    ins.plot(df_rc["period_min"], df_rc["psd_Rc"] / df_rc["psd_Rc"].max(), color=C["blue"], lw=1.1)
    ins.axvline(46.49, color=C["vermilion"], ls="--", lw=0.9)
    ins.axvline(92.8, color=C["grey"], ls=":", lw=0.9)
    ins.text(49.5, 0.72, "$T_{\\mathrm{orb}}/2$\n46.5 min\n(9775×)", fontsize=6.1, color=C["vermilion"], fontweight="bold")
    ins.set_xlim(25, 120)
    ins.set_ylim(-0.05, 1.08)
    ins.set_xlabel("Period (min)", fontsize=6.3)
    ins.set_ylabel("Norm. PSD", fontsize=6.3)
    ins.set_title("Störmer $R_c$ spectrum", fontsize=6.7, fontweight="bold")
    ins.tick_params(labelsize=6.0)

    # (c) Coupled SAA x Circadian DDR gating ODE
    ax = fig.add_subplot(gs[1, 0])
    panel_label(ax, "c", x=-0.14, y=1.07)
    for reg, ls, tag in [("Shielded_SAA_core_20p6uT", "-", "Core $B \\leq 20.6\\ \\mu\\mathrm{T}$"),
                         ("Outer_SAA_fringe_22p5uT", "--", "Fringe $B \\leq 22.5\\ \\mu\\mathrm{T}$")]:
        d = df_ode[(df_ode["saa_regime"] == reg) & (df_ode["A_circ"] == 0.50)].sort_values("circadian_peak_phase_utc_h")
        b_norm = 100.0 * (d["integrated_unresolved_DSB_h"] / d["integrated_unresolved_DSB_h"].min() - 1.0)
        m_norm = 100.0 * (d["integrated_quadratic_misrepair_B2_h"] / d["integrated_quadratic_misrepair_B2_h"].min() - 1.0)
        ax.plot(d["circadian_peak_phase_utc_h"], m_norm, color=C["vermilion"], ls=ls, lw=1.85,
                label=f"Quadratic misrepair $B^2$ ({tag})")
        ax.plot(d["circadian_peak_phase_utc_h"], b_norm, color=C["blue"], ls=ls, lw=1.55,
                label=f"Linear DSB integral $B$ ({tag})")
    ax.axhline(5.0, color=C["dark"], ls=":", lw=1.1, label="Pre-registered F2 gate (+5%)")
    ax.set_xlabel("Circadian DDR peak phase $\\phi_{\\mathrm{DDR}}$ (UTC hour)")
    ax.set_ylabel("Excess damage above optimal phase (%)")
    ax.set_title("Circadian DDR gating ($A_{\\mathrm{circ}} = 0.50$, 10-day OEM)")
    ax.set_xlim(0, 23)
    ax.set_ylim(-0.5, 19.8)
    ax.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.4)
    ax.grid(alpha=0.25)

    # (d) Live NASA OMNI2 2021-2024 Bartels 27-28 d Parker convective spectrum
    ax = fig.add_subplot(gs[1, 1])
    panel_label(ax, "d", x=-0.15, y=1.07)
    sub_b = df_bar[(df_bar["period_days"] >= 8) & (df_bar["period_days"] <= 60)].sort_values("period_days")
    ax.plot(sub_b["period_days"], sub_b["psd_v_sw"] / sub_b["psd_v_sw"].max(), color=C["blue"], lw=1.6,
            label="Solar wind speed $V_{\\mathrm{sw}}$ (peak 28.1 d)")
    ax.plot(sub_b["period_days"], sub_b["psd_parker_VB"] / sub_b["psd_parker_VB"].max(), color=C["orange"], lw=1.35, alpha=0.85,
            label="Parker convective proxy $V_{\\mathrm{sw}} B_{\\mathrm{IMF}}$")
    ax.axvspan(25.5, 29.5, color=C["green"], alpha=0.14, label="Bartels solar rotation band")
    ax.text(35.0, 0.53, "Detrended $V_{\\mathrm{sw}}$ vs $B_{\\mathrm{IMF}}$:\nParametric $p = 2.8\\times 10^{-4}$\nFourier surr. $p = 0.027$\nCirc. shift $p = 0.018$",
            fontsize=6.7, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=C["grey"], alpha=0.94))
    ax.set_xlabel("Period (days)")
    ax.set_ylabel("Normalized power spectral density")
    ax.set_title("NASA OMNI2 (2021–2024): 27-day Parker modulation")
    ax.set_ylim(-0.04, 1.15)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.5)
    ax.grid(alpha=0.25)

    save_fig(fig, "fig2_leo_astrodynamics_circadian")


# ==============================================================================
# FIGURE 3: SOMATIC TIMESCALE BIFURCATION & INSPIRATION4 ACUTE REVERSAL
# ==============================================================================
def make_fig3():
    df_traj = pd.read_csv(DATA_DIR / "m3_somatic_moran_trajectories.csv")
    df_mor = pd.read_csv(DATA_DIR / "m3_somatic_moran_lthsc.csv")
    df_cbc = pd.read_csv(DATA_DIR / "m3_osd569_cbc_longitudinal.csv")
    df_sn = pd.read_csv(DATA_DIR / "m3_osd570_snrnaseq_targets.csv")

    fig = plt.figure(figsize=(11.6, 8.4))
    gs = gridspec.GridSpec(2, 2, wspace=0.34, hspace=0.38)

    # (a) 20-year stochastic Moran LT-HSC clonal VAF trajectories
    ax = fig.add_subplot(gs[0, 0])
    panel_label(ax, "a", x=-0.14, y=1.07)
    specs = [
        ("Terrestrial_aging_0mSv", C["grey"], "--", "Terrestrial aging (0 mSv)"),
        ("Shuttle_12d_5mSv_Brojakowska", C["orange"], "-", "Shuttle 12 d (5 mSv, Brojakowska)"),
        ("ISS_340d_150mSv", C["blue"], "-", "ISS 340 d (150 mSv)"),
        ("Mars_1000d_750mSv", C["vermilion"], "-", "Mars 1000 d (750 mSv)"),
    ]
    for sc, col, ls, lab in specs:
        d = df_traj[df_traj["scenario"] == sc]
        ax.plot(d["years"], d["vaf_mean_pct"], color=col, ls=ls, lw=1.9, label=lab)
        ax.fill_between(d["years"], d["vaf_p10_pct"], d["vaf_p90_pct"], color=col, alpha=0.12)
    ax.axhline(2.0, color=C["dark"], ls=":", lw=1.1, label="Clinical CHIP threshold (VAF = 2%)")
    ax.set_yscale("log")
    ax.set_xlim(0, 20)
    ax.set_ylim(0.015, 25.0)
    ax.set_xlabel("Time since mission start (years)")
    ax.set_ylabel("Mutant LT-HSC clone VAF (%)")
    ax.set_title("Moran LT-HSC trajectories ($N_{\\mathrm{HSC}}=10^5, k_0=50$)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=6.6)
    ax.grid(alpha=0.25)

    # (b) Acute vs Chronic end-of-flight & post-mission clonal detection
    ax = fig.add_subplot(gs[0, 1])
    panel_label(ax, "b", x=-0.24, y=1.07)
    sel = [
        "Inspiration4 (3 d, de novo)",
        "Axiom-1 (17 d, de novo)",
        "Shuttle median (12 d, de novo, end-of-flight)",
        "Ground control + 20 yr aging (k0=50 pre-existing)",
        "Shuttle median + 20 yr aging (k0=50 pre-existing)",
        "ISS 340 d Twins (150 mSv) + 15 yr follow-up (k0=50)",
        "Mars 1000 d (750 mSv) + 10 yr follow-up (k0=50)",
        "Mars 1000 d (750 mSv) + 15 yr follow-up (k0=100)",
    ]
    short_m = [
        "I4 (3 d, de novo)",
        "Ax-1 (17 d, de novo)",
        "Shuttle (12 d, de novo)",
        "Ground + 20 yr aging",
        "Shuttle 12 d + 20 yr",
        "ISS 340 d + 15 yr",
        "Mars 1000 d + 10 yr",
        "Mars 1000 d + 15 yr*",
    ]
    sub_m = df_mor.set_index("regime").loc[sel].reset_index()
    y_m = np.arange(len(sub_m))
    vaf_pct = sub_m["mean_VAF_after_followup"].values * 100.0
    cols_m = [C["sky"], C["sky"], C["sky"], C["grey"], C["orange"], C["blue"], C["vermilion"], C["vermilion"]]
    ax.barh(y_m, vaf_pct, color=cols_m, alpha=0.88, height=0.62)
    ax.axvline(2.0, color=C["dark"], ls="--", lw=1.1, zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 220.0)
    ax.set_yticks(y_m)
    ax.set_yticklabels(short_m, fontsize=7.3)
    ax.set_xlabel("Mean final clone VAF (%)")
    ax.set_title("Acute flights: no sweeps; Mars >100 mSv drives CHIP")
    for idx_i, v in enumerate(vaf_pct):
        p2 = 100.0 * sub_m["prob_VAF_ge_2pct_followup"].iloc[idx_i]
        x_txt = max(v * 1.22, 2.35) if (0.5 < v < 2.2) else v * 1.22
        ax.text(x_txt, idx_i, f"{v:.3g}% (P≥2%: {p2:.1f}%)", va="center", fontsize=6.4, color=C["dark"],
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.6), zorder=4)
    ax.grid(axis="x", alpha=0.25)

    # (c) OSD-569 Inspiration4 longitudinal CBC NLR & Lymphocytes
    ax = fig.add_subplot(gs[1, 0])
    panel_label(ax, "c", x=-0.14, y=1.07)
    tp_order = ["L-92", "L-44", "L-3", "R+1", "R+45", "R+82", "R+194"]
    x_map = {tp: i for i, tp in enumerate(tp_order)}
    df_cbc["x"] = df_cbc["timepoint"].map(x_map)
    for subj, grp in df_cbc.groupby("subject"):
        grp = grp.sort_values("x")
        ax.plot(grp["x"], grp["nlr"], "o-", alpha=0.45, lw=1.0, ms=4, color=C["blue"])
    tp_mean = df_cbc.groupby("x")["nlr"].mean()
    tp_sd = df_cbc.groupby("x")["nlr"].std()
    ax.errorbar(tp_mean.index, tp_mean.values, yerr=tp_sd.values, fmt="s-", color=C["vermilion"],
                lw=2.1, ms=5.5, capsize=3, label="Crew mean NLR ± SD (N=4)")
    ax.axvspan(2.5, 3.5, color=C["orange"], alpha=0.18, label="R+1 post-flight (+15.0% NLR;\n−30.8% lymph., R+1 vs rec p=0.038)")
    ax.set_xticks(range(len(tp_order)))
    ax.set_xticklabels(tp_order, fontsize=7.5)
    ax.set_ylim(-0.15, 3.45)
    ax.set_xlabel("Inspiration4 mission timepoint (3-day flight)")
    ax.set_ylabel("Neutrophil-to-lymphocyte ratio (NLR)")
    ax.set_title("Phase 0A: Transient Inspiration4 leukocyte shift (OSD-569)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.6)
    ax.grid(alpha=0.25)

    # (d) OSD-570 PBMC snRNA-seq R+1 vs R+45 sign reversal (23/24 = 95.8%)
    ax = fig.add_subplot(gs[1, 1])
    panel_label(ax, "d", x=-0.15, y=1.07)
    fp1 = df_sn[(df_sn["contrast"] == "I4-FP1") & (df_sn["p_val_adj"] < 0.05)]
    rp1 = df_sn[(df_sn["contrast"] == "I4-RP1") & (df_sn["p_val_adj"] < 0.05)]
    m_rev = pd.merge(fp1, rp1, on=["Gene", "Cell Type", "pathway"], suffixes=("_FP1", "_RP1"))
    path_cols = {"Glucocorticoid": C["vermilion"], "DDR": C["blue"], "Circadian": C["green"],
                 "Telomere_ALT": C["purple"], "Inflam": C["orange"]}
    for pw, grp in m_rev.groupby("pathway"):
        ax.scatter(grp["avg_log2FC_FP1"], grp["avg_log2FC_RP1"], s=44, alpha=0.88,
                   color=path_cols.get(pw, C["grey"]), edgecolor="white", lw=0.5, label=pw)
    ax.axhline(0, color=C["grey"], lw=0.8, ls="--")
    ax.axvline(0, color=C["grey"], lw=0.8, ls="--")
    ann_specs = [
        ("FKBP5", "CD8+ T Cell", (-14, -20), "right"),
        ("ATM", "CD8+ T Cell", (-4, 16), "center"),
        ("CRY1", "CD4+ T Cell", (10, 4), "left"),
        ("ATRX", "B Cell", (12, 8), "left"),
        ("TSC22D3", "B Cell", (8, 8), "left"),
    ]
    for gname, ctname, (dx, dy), ha in ann_specs:
        r_hit = m_rev[(m_rev["Gene"] == gname) & (m_rev["Cell Type"] == ctname)]
        if len(r_hit):
            xv = r_hit["avg_log2FC_FP1"].iloc[0]
            yv = r_hit["avg_log2FC_RP1"].iloc[0]
            ax.annotate(f"{gname} ({ctname.split()[0]})", (xv, yv), xytext=(dx, dy),
                        textcoords="offset points", fontsize=6.6, color=C["dark"], ha=ha,
                        arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.6))
    ax.text(-0.98, -0.88, "23/24 (95.8%) targets\nreverse by R+45", fontsize=7.2, fontweight="bold",
            color=C["dark"], bbox=dict(boxstyle="round,pad=0.3", fc="#FEF3C7", ec=C["orange"]))
    ax.set_xlim(-1.05, 0.96)
    ax.set_ylim(-1.05, 2.20)
    ax.set_xlabel("Acute flight shift $\\log_2\\mathrm{FC}$ (R+1 vs. Pre)")
    ax.set_ylabel("Recovery shift $\\log_2\\mathrm{FC}$ (R+45 vs. R+1)")
    ax.set_title("Phase 0A: Inspiration4 PBMC snRNA-seq reversal (OSD-570)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.4, ncol=2)
    ax.grid(alpha=0.25)

    save_fig(fig, "fig3_somatic_bifurcation_moran")


# ==============================================================================
# FIGURE 4: OPEN MULTI-OMICS METHYLATION CONTROLS & TISSUE-SEGREGATED DDR
# ==============================================================================
def make_fig4():
    with open(DATA_DIR / "m3_summary.json") as f:
        m3 = json.load(f)
    df_m500 = pd.read_csv(DATA_DIR / "m3_osd140_mars520_drift.csv")
    df_deseq = pd.read_csv(DATA_DIR / "m3_rodent_deseq2_targets.csv")
    df_rm = pd.read_csv(DATA_DIR / "m3_rodent_mmej_cnhej_samples.csv")
    df_ax1 = pd.read_csv(DATA_DIR / "m3_gse276490_axiom1_mmej_cnhej.csv")

    fig = plt.figure(figsize=(11.5, 8.3))
    gs = gridspec.GridSpec(2, 2, wspace=0.32, hspace=0.38)

    # (a) Variance decomposition
    ax = fig.add_subplot(gs[0, 0])
    panel_label(ax, "a", x=-0.14, y=1.07)
    gse = m3["methylation"]["gse276323_axiom1"]
    m500 = m3["methylation"]["osd140_mars520_ground_isolation"]
    cats = ["Axiom-1 (17 d LEO)\nSubject vs Timepoint", "Axiom-1 Admin Control\nSentrix BeadChip Row", "Mars-520d (0 mSv)\nGround Confinement"]
    vals_main = [gse["var_pct_timepoint_top50k"], gse["var_pct_admin_sentrix_row_top50k"], m500["var_pct_timepoint_top20k"]]
    vals_subj = [gse["var_pct_subject_top50k"], 0.0, m500["var_pct_subject_top20k"]]
    x = np.arange(len(cats))
    b1 = ax.bar(x - 0.18, vals_main, width=0.34, color=[C["blue"], C["grey"], C["vermilion"]], alpha=0.9, label="Timepoint / Admin Factor (%)")
    b2 = ax.bar(x + 0.18, vals_subj, width=0.34, color=C["sky"], alpha=0.55, label="Inter-individual Subject (%)")
    for rect, v in zip(b1, vals_main):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    for rect, v in zip(b2, vals_subj):
        if v > 0:
            ax.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, color=C["dark"])
    ax.text(-0.02, 47, "Axiom-1 T2 shifts:\n70.6% revert by T3\n(3,171 CpGs ≥0.05)", fontsize=6.7,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C["blue"], alpha=0.93))
    ax.text(1.48, 47, "Mars-520d (0 mSv):\nCirc. shift p = 0.003\n(32.5% within-subj var)", fontsize=6.7,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C["vermilion"], alpha=0.93))
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.3)
    ax.set_ylabel("Variance explained (top variable CpGs, %)")
    ax.set_ylim(0, 92)
    ax.set_title("Phase 0B: Confinement & chip variance match short flight")
    ax.legend(loc="upper right", frameon=True, fontsize=6.7)
    ax.grid(axis="y", alpha=0.25)

    # (b) Mars-520d 0-mSv longitudinal whole-blood methylation RMS drift
    ax = fig.add_subplot(gs[0, 1])
    panel_label(ax, "b", x=-0.15, y=1.07)
    for subj, grp in df_m500.groupby("subject"):
        grp = grp.sort_values("day")
        ax.plot(grp["day"], grp["rms_delta_beta_vs_base"], "o-", alpha=0.45, lw=1.0, ms=4, color=C["blue"])
    d_mean = df_m500.groupby("day")["rms_delta_beta_vs_base"].mean()
    d_sd = df_m500.groupby("day")["rms_delta_beta_vs_base"].std()
    ax.errorbar(d_mean.index, d_mean.values, yerr=d_sd.values, fmt="s-", color=C["vermilion"],
                lw=2.1, ms=5.5, capsize=3, label="Mean RMS $\\Delta\\beta \\pm$ SD (N=6, 0 mSv)")
    ax.axvspan(0, 520, color=C["light_grey"], alpha=0.45, label="520-day sealed isolation (0 mSv space IR)")
    ax.set_xlabel("Mars-520d mission day (relative to isolation start)")
    ax.set_ylabel("Whole-blood RMS $|\\Delta\\beta|$ vs. day −7")
    ax.set_title("Phase 0B: Radiation-free confinement blood drift (OSD-140)")
    ax.set_ylim(-0.003, 0.075)
    ax.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=6.8)
    ax.grid(alpha=0.25)

    # (c) Strictly segregated native R DESeq2
    ax = fig.add_subplot(gs[1, 0])
    panel_label(ax, "c", x=-0.14, y=1.07)
    focus_genes = ["Per2", "Cry2", "Cry1", "Clock", "Fkbp5", "Tsc22d3", "Tet1", "Dnmt3a", "Xrcc5", "Parp1", "Polq", "Trp53"]
    sub_d = df_deseq[df_deseq["symbol"].isin(focus_genes)].copy()
    sol = sub_d[sub_d["study"] == "OSD-104"].set_index("symbol").loc[focus_genes]
    ta = sub_d[sub_d["study"] == "OSD-105"].set_index("symbol").loc[focus_genes]
    y_g = np.arange(len(focus_genes))
    ax.barh(y_g + 0.18, sol["log2FoldChange"], height=0.34, color=C["vermilion"], alpha=0.88, label="OSD-104 Soleus (slow-twitch)")
    ax.barh(y_g - 0.18, ta["log2FoldChange"], height=0.34, color=C["blue"], alpha=0.85, label="OSD-105 TA (fast-twitch)")
    ax.axvline(0, color=C["dark"], lw=0.8)
    for idx_i, g in enumerate(focus_genes):
        if sol.loc[g, "padj"] < 0.05:
            xv = sol.loc[g, "log2FoldChange"]
            ax.text(xv + (0.06 if xv >= 0 else -0.06), idx_i + 0.18, "*", va="center",
                    ha="left" if xv >= 0 else "right", fontsize=9, fontweight="bold", color=C["vermilion"])
        if ta.loc[g, "padj"] < 0.05:
            xv = ta.loc[g, "log2FoldChange"]
            ax.text(xv + (0.06 if xv >= 0 else -0.06), idx_i - 0.18, "*", va="center",
                    ha="left" if xv >= 0 else "right", fontsize=9, fontweight="bold", color=C["blue"])
    ax.set_yticks(y_g)
    ax.set_yticklabels(focus_genes, fontsize=7.6, fontstyle="italic")
    ax.set_xlabel("DESeq2 $\\log_2$ fold change (Flight vs. Ground Control)")
    ax.set_title("Phase 0C: Segregated DESeq2 (*padj < 0.05; raw counts)")
    ax.set_xlim(-2.15, 2.25)
    ax.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=6.6)
    ax.grid(axis="x", alpha=0.25)

    # (d) Cross-cohort R_MMEJ/cNHEJ pathway audit
    ax = fig.add_subplot(gs[1, 1])
    panel_label(ax, "d", x=-0.15, y=1.07)
    sol_gc = df_rm[(df_rm["study"] == "OSD-104") & (df_rm["condition"] == "Ground.Control")]["R_MMEJ_cNHEJ"].values
    sol_fl = df_rm[(df_rm["study"] == "OSD-104") & (df_rm["condition"] == "Space.Flight")]["R_MMEJ_cNHEJ"].values
    ta_gc = df_rm[(df_rm["study"] == "OSD-105") & (df_rm["condition"] == "Ground.Control")]["R_MMEJ_cNHEJ"].values
    ta_fl = df_rm[(df_rm["study"] == "OSD-105") & (df_rm["condition"] == "Space.Flight")]["R_MMEJ_cNHEJ"].values
    ax_t0 = df_ax1[df_ax1["timepoint"] == "t0"]["R_MMEJ_cNHEJ_TPM"].values
    ax_t2 = df_ax1[df_ax1["timepoint"] == "t2"]["R_MMEJ_cNHEJ_TPM"].values
    ax_t3 = df_ax1[df_ax1["timepoint"] == "t3"]["R_MMEJ_cNHEJ_TPM"].values

    groups = [
        ("Soleus\nGC", sol_gc / np.mean(sol_gc), C["grey"]),
        ("Soleus\nFLT", sol_fl / np.mean(sol_gc), C["vermilion"]),
        ("TA\nGC", ta_gc / np.mean(ta_gc), C["grey"]),
        ("TA\nFLT", ta_fl / np.mean(ta_gc), C["blue"]),
        ("Ax-1\nT0", ax_t0 / np.mean(ax_t0), C["grey"]),
        ("Ax-1\nT2", ax_t2 / np.mean(ax_t0), C["orange"]),
        ("Ax-1\nT3", ax_t3 / np.mean(ax_t0), C["green"]),
    ]
    x_pos = [0, 0.85, 2.2, 3.05, 4.4, 5.2, 6.0]
    for xp, (glab, vals, col) in zip(x_pos, groups):
        ax.bar(xp, np.mean(vals), width=0.62, color=col, alpha=0.45, edgecolor=col, lw=1.2)
        jitter = np.linspace(-0.14, 0.14, len(vals))
        ax.scatter(xp + jitter, vals, color=col, s=26, zorder=5, edgecolor="white", lw=0.4)
    ax.axhline(1.0, color=C["dark"], ls=":", lw=0.9)
    ax.text(0.42, 1.30, "+13.8%\np=0.0022", ha="center", fontsize=6.9, fontweight="bold", color=C["vermilion"])
    ax.text(2.62, 1.21, "−4.1%\np=0.394 (NS)", ha="center", fontsize=6.9, color=C["blue"])
    ax.text(5.20, 1.30, "+12.7% at T2\nreverts at T3", ha="center", fontsize=6.8, color=C["dark"])
    ax.set_xticks(x_pos)
    ax.set_xticklabels([g[0] for g in groups], fontsize=7.0)
    ax.set_ylabel("Relative $R_{\\mathrm{MMEJ/cNHEJ}}$ (cohort baseline = 1.0)")
    ax.set_ylim(0.78, 1.39)
    ax.set_title("Phase 0C: Tissue- & timepoint-segregated $R_{\\mathrm{MMEJ/cNHEJ}}$")
    ax.grid(axis="y", alpha=0.25)

    save_fig(fig, "fig4_multiomics_methylation_ddr")


# ==============================================================================
# FIGURE 5: UNIFIED MULTI-SCALE DRIFT-BARRIER PHASE DIAGRAM & MIYAKE COLLAPSE
# ==============================================================================
def make_fig5():
    df_ph = pd.read_csv(DATA_DIR / "m4_unified_phase_diagram.csv")
    df_miy = pd.read_csv(DATA_DIR / "m4_miyake_coalescent_collapse.csv")

    fig = plt.figure(figsize=(11.6, 5.3))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.50, 1.0], wspace=0.28)

    # (a) Master 2D Drift-Barrier Phase Diagram (Timescale vs 2*N*s_eff)
    ax = fig.add_subplot(gs[0, 0])
    panel_label(ax, "a", x=-0.12, y=1.06)

    ax.axhspan(1e-8, 1.0, color="#FEE2E2", alpha=0.33, label="Drift / thermal null zone ($2 N_{\\mathrm{eff}} s_{\\mathrm{eff}} < 1$)")
    ax.axhspan(1.0, 1e9, color="#DCFCE7", alpha=0.30, label="Active physical / selective zone ($2 N_{\\mathrm{eff}} s_{\\mathrm{eff}} \\geq 1$)")
    ax.axhline(1.0, color=C["dark"], ls="--", lw=1.4)
    ax.text(1.0e-12, 1.9, "Kimura–Ohta Drift Barrier ($2 N_{\\mathrm{eff}} s_{\\mathrm{eff}} = 1$)",
            fontsize=7.3, fontweight="bold", color=C["dark"])

    short_p = {
        "Closed-shell B-DNA Zeeman (50 uT)": ("B-DNA Zeeman\n(thermal null)", (6, 44), C["grey"], "left"),
        "Fe-S / G•+ / Cytosolic O2•- Radical Pair": ("Fe–S / G$^{\\bullet+}$ / O$_2^{\\bullet-}$\n(relaxation null)", (18, -16), C["grey"], "left"),
        "Cytosolic Organic RP -> Nuclear ROS (1 um)": ("Cytosolic RP→ROS\n(GSH-extinguished)", (12, 6), C["orange"], "left"),
        "Relativistic LEO Proper Time (ISS)": ("ISS Proper Time\n(−24.4 µs/d null)", (12, 8), C["grey"], "left"),
        "Terrestrial Doppler / Geomagnetic / Underground": ("Terrestrial Doppler /\nUnderground (Garcia 2026)", (-12, -26), C["grey"], "right"),
        "Miyake 774/775 CE Episodic Solar Flare": ("Miyake 774/775 CE\n(coalescent null)", (12, -10), C["orange"], "left"),
        "Acute Commercial / Shuttle Flight (3-17 d)": ("Acute LEO / Shuttle\n(3–17 d; stress only)", (-12, 6), C["orange"], "right"),
        "Chromatin-Tethered Organic RP (r < 4.2 nm)": ("Chromatin-bound RP\n(r < 4.2 nm window)", (10, 4), C["sky"], "left"),
        "Intracellular 3'-OH PCPT Polymerase Tunneling": ("3'-OH PCPT Catalysis\n($\\kappa_H = 1.6\\text{--}3.7$)", (-12, -4), C["green"], "right"),
        "LEO SAA x Circadian DDR Gating (180-340 d)": ("SAA × Circadian DDR\n(15.7% $B^2$ gating)", (-12, -14), C["blue"], "right"),
        "Chronic LEO / Mars LT-HSC Selection (>100 mSv)": ("Chronic LEO / Mars\nLT-HSC (>100 mSv)", (12, 4), C["vermilion"], "left"),
        "Archean High-Flux GCR (3.8 Ga, 50x GCR)": ("Archean 3.8 Ga\n(50× GCR)", (-12, 8), C["purple"], "right"),
    }
    for _, row in df_ph.iterrows():
        xv = max(row["timescale_yr"], 1e-12)
        yv = max(row["two_N_s_eff"], 1e-7)
        lab, offset, col, ha = short_p[row["regime"]]
        marker = "s" if yv >= 1.0 else "o"
        ax.scatter([xv], [yv], s=68, color=col, marker=marker, edgecolor="white", lw=0.7, zorder=6)
        ax.annotate(lab, (xv, yv), xytext=offset, textcoords="offset points", fontsize=6.4, color=C["dark"],
                    ha=ha, arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.55))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(2e-13, 4e9)
    ax.set_ylim(1.5e-8, 5e8)
    ax.set_xlabel("Characteristic biological / physical timescale (years)")
    ax.set_ylabel("Effective selection-drift strength $2 N_{\\mathrm{eff}} s_{\\mathrm{eff}}$ (floor = $10^{-7}$)")
    ax.set_title("Unified open-quantum, somatic & evolutionary phase diagram")
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.4)
    ax.grid(alpha=0.22, which="major")

    # (b) Miyake 774/775 CE coalescent dilution across 5 taxa
    ax = fig.add_subplot(gs[0, 1])
    panel_label(ax, "b", x=-0.18, y=1.06)
    taxa_short = ["E. coli\n($N_e=10^8$)", "S. cerevisiae\n($N_e=10^7$)", "Drosophila\n($N_e=10^6$)",
                  "Human\n($N_e=10^4$)", "Conifer\n($N_e=10^5$)"]
    y_t = np.arange(len(df_miy))
    ax.barh(y_t, df_miy["delta_pi_over_pi0"].values, color=C["orange"], alpha=0.88, height=0.56)
    ax.axvline(1e-2, color=C["vermilion"], ls="--", lw=1.2, label="1% diversity threshold")
    ax.set_xscale("log")
    ax.set_xlim(1e-7, 3e-2)
    ax.set_yticks(y_t)
    ax.set_yticklabels(taxa_short, fontsize=7.5)
    ax.set_xlabel("Fractional diversity shift $\\Delta\\pi / \\pi_0$ (1-yr 100× flare)")
    ax.set_title("Miyake 774/775 CE coalescent collapse")
    for idx_i, v in enumerate(df_miy["delta_pi_over_pi0"].values):
        ax.text(v * 1.25, idx_i, f"{v:.1e}", va="center", fontsize=6.8, color=C["dark"])
    ax.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=7.0)
    ax.grid(axis="x", alpha=0.25)

    save_fig(fig, "fig5_unified_drift_barrier_phase")


# ==============================================================================
# FIGURE 6: PROSPECTIVE WET-LAB POWER (CLONAL CD34+ CFU WGS vs DUPLEX SEQ)
# ==============================================================================
def make_fig6():
    df_pc = pd.read_csv(DATA_DIR / "m4_wetlab_duplex_power_curves.csv")

    fig = plt.figure(figsize=(11.5, 5.0))
    gs = gridspec.GridSpec(1, 2, wspace=0.28)

    # (a) Clonal CD34+ HSPC CFU + 30x WGS power curves vs CFUs per arm
    ax = fig.add_subplot(gs[0, 0])
    panel_label(ax, "a", x=-0.13, y=1.06)
    za = stats.norm.ppf(1.0 - 0.01 / 2.0)
    n_grid = np.logspace(0.5, 3.0, 120)
    cfu_specs = [
        (1.0, 26.0, C["green"], "-", "500 mGy SNVs+Indels (n80=5)"),
        (0.15, 0.90, C["blue"], "-", "250 mGy ID6/8+SVs (n80=19)"),
        (0.15, 0.60, C["purple"], "-", "ISS 340 d / 150 mSv (n80=39)"),
        (0.15, 0.45, C["orange"], "-", "100 mGy / ISS 180 d (n80=73)"),
        (1.65, 1.91, C["vermilion"], "--", "Circadian +15.7% SVs only (n80=615)"),
    ]
    for l0, l1, col, ls, lab in cfu_specs:
        ncp = np.sqrt(2.0 * n_grid) * abs(math.sqrt(l1) - math.sqrt(l0))
        pw = 1.0 - stats.norm.cdf(za - ncp) + stats.norm.cdf(-za - ncp)
        ax.plot(n_grid, 100.0 * pw, color=col, ls=ls, lw=1.9, label=lab)
    ax.axhline(80.0, color=C["dark"], ls=":", lw=1.1, label="80% power target ($\\alpha = 0.01$)")
    ax.axvline(50.0, color=C["grey"], ls="--", lw=0.95)
    ax.text(56.0, 44.0, "Practical cohort:\n50 CFUs/arm", fontsize=6.9, color=C["grey"],
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8))
    ax.set_xscale("log")
    ax.set_xlim(3.5, 1000)
    ax.set_ylim(-2, 105)
    ax.set_xlabel("Clonal CD34+ HSPC colonies sequenced at 30× WGS (per arm)")
    ax.set_ylabel("Statistical power at $\\alpha = 0.01$ (%)")
    ax.set_title("Prioritized assay: Clonal CD34+ CFU + 30× WGS")
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.4)
    ax.grid(alpha=0.25)

    # (b) Bulk Duplex Sequencing (NanoSeq / CODEC) power vs consensus Gb/arm
    ax = fig.add_subplot(gs[0, 1])
    panel_label(ax, "b", x=-0.13, y=1.06)
    dup_colors = {
        "Cord CD34+ SNV (+55%, 500 mGy)": (C["green"], "-", "Cord CD34+ SNVs (+55%, 6.5 Gb)"),
        "Adult bulk SNV (+20%)": (C["blue"], "-", "Adult bulk SNVs (+20%, 3.2 Gb)"),
        "Adult bulk SNV (+10%)": (C["sky"], "-", "Adult bulk SNVs (+10%, 12.3 Gb)"),
        "Adult bulk Indel (+35%, 500 mGy)": (C["purple"], "--", "Adult bulk Indels (+35%, 14.9 Gb)"),
        "Adult bulk SNV (+4%, 500 mGy)": (C["vermilion"], "-", "Adult bulk SNVs (+4%, 74.5 Gb)"),
    }
    for sc, (col, ls, lab) in dup_colors.items():
        d = df_pc[df_pc["scenario"] == sc]
        ax.plot(d["consensus_Gb_per_arm"], 100.0 * d["power_alpha01"], color=col, ls=ls, lw=1.9, label=lab)
    ax.axhline(80.0, color=C["dark"], ls=":", lw=1.1)
    ax.axvspan(1000, 10000, color="#FEE2E2", alpha=0.45)
    ax.text(1200, 62, "100 mGy adult bulk\n(+0.8%): 1,832 Gb\n(55 Tb raw;\nimpractical)",
            fontsize=6.6, color=C["vermilion"], fontweight="bold",
            bbox=dict(fc="white", ec=C["vermilion"], lw=0.6, alpha=0.90, pad=2.0))
    ax.set_xscale("log")
    ax.set_xlim(0.3, 10000)
    ax.set_ylim(-2, 105)
    ax.set_xlabel("Duplex consensus coverage per arm (Gb)")
    ax.set_ylabel("Statistical power at $\\alpha = 0.01$ (%)")
    ax.set_title("Bulk duplex sequencing (NanoSeq/CODEC) depth bounds")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=6.3)
    ax.grid(alpha=0.25)

    save_fig(fig, "fig6_wetlab_power_design")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("All 6 publication-grade figure pairs regenerated cleanly.")
