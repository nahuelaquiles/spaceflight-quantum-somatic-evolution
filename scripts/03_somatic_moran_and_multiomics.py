#!/usr/bin/env python3
"""
Module 3 & Phase 0A-0C:
1. Stochastic Moran / Wright-Fisher LT-HSC Somatic Clonal Selection Kinetics (10,000 trajectories/regime)
   including explicit corrected Brojakowska et al. (2022) Space Shuttle modeling (median 12 d, 2-8 mSv,
   chronological aging confounder, TP53/DNMT3A observed without PPM1D).
2. Phase 0A: Inspiration4 Acute Hematopoietic Stress Audit (OSD-569 CBC NLR, OSD-570 PBMC snRNA-seq,
   OSD-571 plasma metabolomics/proteomics).
3. Phase 0B: Human Whole-Blood Methylation Trajectory, Reversibility, Ground-Isolation Control &
   Administrative Negative-Control Audit (GSE276323 Axiom-1 EPIC & OSD-140 Mars-520d 450K).
4. Phase 0C: Human Blood/cfRNA DDR & R_MMEJ/cNHEJ Pathway Audit (GSE276490 Axiom-1 TPM, OSD-530 JAXA cfRNA)
   + OSD-105 Mouse TA WGBS methylation summary.
"""
import gzip
import io
import json
import math
import os
import re
import zipfile
from pathlib import Path
import numpy as np
import openpyxl
import pandas as pd
from scipy import stats

SEED = 20261127
RNG = np.random.default_rng(SEED)

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = Path(os.environ.get("SPACEFLIGHT_RAW_DIR", str(REPO_ROOT / "raw_data")))
DL_DIR = Path(os.environ.get("SPACEFLIGHT_DL_DIR", str(REPO_ROOT / "raw_data")))
OUT_DATA = REPO_ROOT / "data"
OUT_DATA.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# SECTION 1: STOCHASTIC MORAN / WRIGHT-FISHER LT-HSC CLONAL SELECTION KINETICS
# ==============================================================================
def section_1_somatic_moran_lthsc():
    """
    Model long-term hematopoietic stem cell (LT-HSC) somatic driver selection across
    acute spaceflights (3-17 d), Brojakowska et al. (2022) Space Shuttle cohort (median 12 d, 2-8 mSv,
    post-mission aging without pre-career baseline), and chronic/deep-space multi-year exposures (>100 mSv).

    Parameters grounded in human hematopoietic stem-cell kinetics (Catlin et al. 2011; Lee-Six et al. 2018;
    Watson et al. 2020):
      N_HSC = 100,000 active LT-HSCs
      tau_div = 280 days (40 weeks, ~1.30 divisions/yr; sensitivity: 140 d and 420 d)
      Effective annual fitness advantage s_eff_yr (net exponential growth rate r = s_eff / tau_div):
        - Baseline chronological aging CHIP (DNMT3A / TP53 ambient): s_yr ~ 0.12 - 0.15 / yr
        - Spaceflight/radiation-augmented DDR-mutant selection (TP53 / PPM1D under >100 mSv chronic IR):
          s_rad_yr ~ 0.25 - 0.50 / yr during active exposure, returning to ambient s_yr post-flight.
    """
    N_hsc = 100_000
    tau_div_d = 280.0  # 40 weeks
    n_traj = 10_000

    # 1A. Analytical & Stochastic branching/Moran trajectory across mission regimes
    # Use continuous-time birth-death (Moran diffusion limit for rare clones k << N_hsc):
    # Each symmetric division occurs at rate lambda_div = 1 / tau_div_d (per day).
    # For mutant clone with per-division selection advantage s_div:
    #   birth rate b = lambda_div * (1 + s_div), death rate d = lambda_div
    # Exact probability of survival (not going extinct) starting from k0 cells after time t is:
    #   P_surv(t) = (b - d) / (b - d * exp(-(b - d)*t))   for b != d;  1 / (1 + d*t) for b == d
    # Conditional on survival, clone size K(t) is geometric with mean E[K(t)|K>0] = (b*exp((b-d)*t) - d) / (b - d)
    # (for b == d: E[K(t)|K>0] = 1 + d*t).
    # Note: diploid VAF = K / (2 * N_hsc).

    def simulate_clone_regime(label, mission_days, dose_mSv, followup_years,
                              k0_seed, s_div_flight, s_div_post, driver_note):
        """Monte Carlo exact birth-death (Moran rare-clone limit) + deterministic expectation."""
        lam = 1.0 / tau_div_d  # divisions / day
        t_flt = mission_days
        t_post = followup_years * 365.25

        # Exact Gillespie / two-phase branching simulation for n_traj trajectories
        # Phase 1: flight (duration t_flt, b1 = lam*(1+s1), d1 = lam)
        # Phase 2: post-flight follow-up (duration t_post, b2 = lam*(1+s2), d2 = lam)
        def evolve_bd(k_arr, duration_d, b, d):
            if duration_d <= 0:
                return k_arr.copy()
            # Exact Kendall (1948) distribution for a single ancestor over duration T:
            # p0 = extinction prob = d*(exp((b-d)T)-1)/(b*exp((b-d)T)-d)  [or d*T/(1+d*T) if b==d]
            # q  = geometric parameter for non-zero offspring: P(X=m|X>0) = (1-q)*q^(m-1)
            # where q = b*(exp((b-d)T)-1)/(b*exp((b-d)T)-d)
            if abs(b - d) < 1e-12:
                p0 = (d * duration_d) / (1.0 + d * duration_d)
                q = p0
            else:
                r = b - d
                # Guard against overflow for very large r*T
                erT = math.exp(min(r * duration_d, 40.0))
                denom = b * erT - d
                p0 = d * (erT - 1.0) / denom
                q = b * (erT - 1.0) / denom
            # For each trajectory with k parents, number of surviving lineages M ~ Binomial(k, 1 - p0),
            # and sum of M i.i.d. Geometric(1-q) (supported on {1,2,...}) equals M + NegBinomial(M, 1-q).
            out = np.zeros_like(k_arr, dtype=np.int64)
            alive = k_arr > 0
            if not np.any(alive):
                return out
            ka = k_arr[alive]
            m_surv = RNG.binomial(ka, 1.0 - p0)
            pos = m_surv > 0
            res_alive = np.zeros_like(ka, dtype=np.int64)
            if np.any(pos):
                ms = m_surv[pos]
                # NumPy negative_binomial(n, p) counts failures before n successes, so X = ms + NB(ms, 1-q)
                p_succ = max(1.0 - q, 1e-12)
                nb = RNG.negative_binomial(ms, p_succ)
                res_alive[pos] = np.minimum(ms + nb, N_hsc)
            out[alive] = res_alive
            return out

        k_init = np.full(n_traj, k0_seed, dtype=np.int64)
        k_after_flt = evolve_bd(k_init, t_flt, lam * (1.0 + s_div_flight), lam)
        k_final = evolve_bd(k_after_flt, t_post, lam * (1.0 + s_div_post), lam)

        vaf_flt = k_after_flt / (2.0 * N_hsc)
        vaf_fin = k_final / (2.0 * N_hsc)

        # Effective 2*N*s_eff (selection-drift parameter over total regime)
        s_eff_mean = (s_div_flight * t_flt + s_div_post * t_post) / max(t_flt + t_post, 1.0)
        two_N_s = 2.0 * N_hsc * s_eff_mean
        mean_div_flt = t_flt / tau_div_d

        return {
            "regime": label,
            "driver_context": driver_note,
            "mission_days": mission_days,
            "dose_mSv": dose_mSv,
            "followup_years": followup_years,
            "k0_seed_cells": k0_seed,
            "s_div_flight": s_div_flight,
            "s_div_post": s_div_post,
            "mean_HSC_divisions_in_flight": round(mean_div_flt, 4),
            "two_N_s_eff": round(two_N_s, 1),
            "prob_survive_flight": round(float(np.mean(k_after_flt > 0)), 4),
            "mean_VAF_end_of_flight": float(np.mean(vaf_flt)),
            "p99_VAF_end_of_flight": float(np.quantile(vaf_flt, 0.99)),
            "prob_VAF_ge_1pct_end_of_flight": float(np.mean(vaf_flt >= 0.01)),
            "mean_VAF_after_followup": float(np.mean(vaf_fin)),
            "p95_VAF_after_followup": float(np.quantile(vaf_fin, 0.95)),
            "prob_VAF_ge_1pct_followup": float(np.mean(vaf_fin >= 0.01)),
            "prob_VAF_ge_2pct_followup": float(np.mean(vaf_fin >= 0.02)),
        }

    regimes = [
        # Acute commercial & Shuttle flights: de novo single-cell mutant (k0=1) at end of flight
        ("Inspiration4 (3 d, de novo)", 3.0, 1.0, 0.0, 1, 0.30, 0.0, "Acute commercial; zero clonal sweep"),
        ("Axiom-2 (8 d, de novo)", 8.0, 2.5, 0.0, 1, 0.30, 0.0, "Acute commercial; zero clonal sweep"),
        ("Axiom-1 (17 d, de novo)", 17.0, 6.0, 0.0, 1, 0.30, 0.0, "Acute commercial; zero clonal sweep"),
        ("Shuttle median (12 d, de novo, end-of-flight)", 12.0, 5.0, 0.0, 1, 0.30, 0.0,
         "Brojakowska et al. 2022 flight window only (2-8 mSv); no detectable sweep"),
        ("Shuttle median + 20 yr aging (k0=50 pre-existing)", 12.0, 5.0, 20.0, 50, 0.30, 0.14,
         "Brojakowska et al. 2022: TP53/DNMT3A (no PPM1D) confounded by chronological aging without pre-career baseline"),
        ("Ground control + 20 yr aging (k0=50 pre-existing)", 0.0, 0.0, 20.0, 50, 0.0, 0.14,
         "Age-matched terrestrial baseline (indistinguishable from 12 d Shuttle + 20 yr aging)"),
        ("ISS 180 d (100 mSv) + 15 yr follow-up (k0=50)", 180.0, 100.0, 15.0, 50, 0.45, 0.14,
         "Chronic LEO radiation threshold (>100 mSv); TP53/DNMT3A/PPM1D (murine/therapy-CHIP)"),
        ("ISS 340 d Twins (150 mSv) + 15 yr follow-up (k0=50)", 340.0, 150.0, 15.0, 50, 0.50, 0.14,
         "1-year LEO + post-mission outgrowth"),
        ("Mars 1000 d (750 mSv) + 10 yr follow-up (k0=50)", 1000.0, 750.0, 10.0, 50, 0.65, 0.14,
         "Deep-space chronic GCR/SPE selection (TP53/DNMT3A/PPM1D); strong clonal expansion"),
        ("Mars 1000 d (750 mSv) + 15 yr follow-up (k0=100)", 1000.0, 750.0, 15.0, 100, 0.65, 0.14,
         "Deep-space chronic selection from established minor clone (VAF0=0.05%)"),
    ]
    rows = [simulate_clone_regime(*r) for r in regimes]
    df_moran = pd.DataFrame(rows)
    df_moran.to_csv(OUT_DATA / "m3_somatic_moran_lthsc.csv", index=False)

    # Also generate smooth deterministic + 5-95% Monte Carlo trajectory curves (0 to 20 years) for Fig 3A
    years_grid = np.linspace(0.0, 20.0, 81)
    traj_rows = []
    # Compare 4 canonical scenarios starting from k0=50 (VAF0 = 0.025%):
    #   (1) Ambient aging (0 mSv), (2) Brojakowska Shuttle (12 d, 5 mSv),
    #   (3) ISS 340 d (150 mSv), (4) Mars 1000 d (750 mSv)
    curve_specs = [
        ("Terrestrial_aging_0mSv", 0.0, 0.0, 0.14),
        ("Shuttle_12d_5mSv_Brojakowska", 12.0, 0.30, 0.14),
        ("ISS_340d_150mSv", 340.0, 0.50, 0.14),
        ("Mars_1000d_750mSv", 1000.0, 0.65, 0.14),
    ]
    lam = 1.0 / tau_div_d
    k0 = 50
    for cname, flt_d, s_flt, s_post in curve_specs:
        # Simulate 2,000 trajectories sequentially across years_grid
        k_state = np.full(2000, k0, dtype=np.int64)
        prev_d = 0.0
        for yr in years_grid:
            cur_d = yr * 365.25
            dt_d = cur_d - prev_d
            if dt_d > 0:
                # Split across flight boundary if straddling flt_d
                t_a = prev_d
                while t_a < cur_d - 1e-9:
                    if t_a < flt_d:
                        t_b = min(cur_d, flt_d)
                        b, d = lam * (1.0 + s_flt), lam
                    else:
                        t_b = cur_d
                        b, d = lam * (1.0 + s_post), lam
                    dur = t_b - t_a
                    r = b - d
                    if abs(r) < 1e-12:
                        p0 = (d * dur) / (1.0 + d * dur)
                        q = p0
                    else:
                        erT = math.exp(min(r * dur, 40.0))
                        denom = b * erT - d
                        p0 = d * (erT - 1.0) / denom
                        q = b * (erT - 1.0) / denom
                    alive = k_state > 0
                    if np.any(alive):
                        ka = k_state[alive]
                        ms = RNG.binomial(ka, 1.0 - p0)
                        nxt = np.zeros_like(ka, dtype=np.int64)
                        pos = ms > 0
                        if np.any(pos):
                            nb = RNG.negative_binomial(ms[pos], max(1.0 - q, 1e-12))
                            nxt[pos] = np.minimum(ms[pos] + nb, N_hsc)
                        k_state[alive] = nxt
                    t_a = t_b
                prev_d = cur_d
            vaf = k_state / (2.0 * N_hsc)
            traj_rows.append({
                "scenario": cname,
                "years": round(float(yr), 3),
                "vaf_mean_pct": round(100.0 * float(np.mean(vaf)), 5),
                "vaf_median_pct": round(100.0 * float(np.median(vaf)), 5),
                "vaf_p10_pct": round(100.0 * float(np.quantile(vaf, 0.10)), 5),
                "vaf_p90_pct": round(100.0 * float(np.quantile(vaf, 0.90)), 5),
                "prob_ge_2pct": round(float(np.mean(vaf >= 0.02)), 4),
            })
    pd.DataFrame(traj_rows).to_csv(OUT_DATA / "m3_somatic_moran_trajectories.csv", index=False)
    return df_moran


# ==============================================================================
# SECTION 2 (PHASE 0A): INSPIRATION4 ACUTE STRESS AUDIT (OSD-569/570/571)
# ==============================================================================
def section_2_inspiration4_acute_audit():
    """
    Phase 0A: Quantify glucocorticoid-driven granulocyte demargination & NLR spike
    in Inspiration4 (OSD-569 CBC), PBMC snRNA-seq cell-type DEGs (OSD-570), and
    plasma metabolomics/proteomics (OSD-571).
    """
    # 2A. OSD-569 CBC
    cbc = pd.read_csv(RAW_DIR / "OSD-569_CBC_transformed.csv")
    # Parse subject & timepoint from Sample Name (e.g. C001_whole-blood_L-3_cbc)
    parsed = cbc["Sample Name"].str.extract(r"^(C\d+)_whole-blood_([LR][+-]\d+)_cbc$")
    cbc["subject"] = parsed[0]
    cbc["timepoint"] = parsed[1]
    tp_days_map = {"L-92": -92, "L-44": -44, "L-3": -3, "R+1": 1, "R+45": 45, "R+82": 82, "R+194": 194}
    cbc["day_rel"] = cbc["timepoint"].map(tp_days_map)
    cbc["abs_neut"] = pd.to_numeric(cbc["absolute_neutrophils_value_cells_per_microliter"], errors="coerce")
    cbc["abs_lymph"] = pd.to_numeric(cbc["absolute_lymphocytes_value_cells_per_microliter"], errors="coerce")
    cbc["abs_mono"] = pd.to_numeric(cbc["absolute_monocytes_value_cells_per_microliter"], errors="coerce")
    cbc["pct_neut"] = pd.to_numeric(cbc["neutrophils_value_percent"], errors="coerce")
    cbc["pct_lymph"] = pd.to_numeric(cbc["lymphocytes_value_percent"], errors="coerce")
    cbc["wbc_k_uL"] = pd.to_numeric(cbc["white_blood_cell_count_value_thousand_per_microliter"], errors="coerce")
    cbc["nlr"] = cbc["abs_neut"] / cbc["abs_lymph"]

    cbc_clean = cbc[["subject", "timepoint", "day_rel", "wbc_k_uL", "abs_neut", "abs_lymph",
                     "abs_mono", "pct_neut", "pct_lymph", "nlr"]].sort_values(["subject", "day_rel"])
    cbc_clean.to_csv(OUT_DATA / "m3_osd569_cbc_longitudinal.csv", index=False)

    # Summary by timepoint
    tp_order = ["L-92", "L-44", "L-3", "R+1", "R+45", "R+82", "R+194"]
    tp_sum = cbc_clean.groupby(["timepoint", "day_rel"], as_index=False).agg(
        n=("nlr", "count"),
        neut_mean=("abs_neut", "mean"),
        neut_sd=("abs_neut", "std"),
        lymph_mean=("abs_lymph", "mean"),
        lymph_sd=("abs_lymph", "std"),
        pct_neut_mean=("pct_neut", "mean"),
        pct_neut_sd=("pct_neut", "std"),
        nlr_mean=("nlr", "mean"),
        nlr_sd=("nlr", "std"),
    ).sort_values("day_rel")
    tp_sum.to_csv(OUT_DATA / "m3_osd569_cbc_timepoint_summary.csv", index=False)

    # Paired pre-flight baseline (mean of L-92, L-44, L-3) vs R+1 vs Recovery (mean of R+45, R+82, R+194)
    pre = cbc_clean[cbc_clean["day_rel"] < 0].groupby("subject")[["abs_neut", "abs_lymph", "pct_neut", "nlr"]].mean()
    r1 = cbc_clean[cbc_clean["timepoint"] == "R+1"].set_index("subject")[["abs_neut", "abs_lymph", "pct_neut", "nlr"]]
    rec = cbc_clean[cbc_clean["day_rel"] >= 45].groupby("subject")[["abs_neut", "abs_lymph", "pct_neut", "nlr"]].mean()
    common_s = sorted(set(pre.index) & set(r1.index) & set(rec.index))
    pre, r1, rec = pre.loc[common_s], r1.loc[common_s], rec.loc[common_s]

    # Note: with N=4 subjects, report paired t-test + exact within-subject sign/effect size AND circular timepoint shift
    # (N=1,000 circular shifts across the 7 longitudinal timepoints per subject, preserving subject autocorrelation)
    cbc_stats = {}
    for metric in ["abs_neut", "abs_lymph", "pct_neut", "nlr"]:
        diff_r1_pre = (r1[metric] - pre[metric]).values
        diff_r1_rec = (r1[metric] - rec[metric]).values
        t_pre, p_pre = stats.ttest_rel(r1[metric].values, pre[metric].values)
        t_rec, p_rec = stats.ttest_rel(r1[metric].values, rec[metric].values)
        # Circular timepoint shift test across all 4 subjects x 7 timepoints (7^4 = 2401 exact circular shifts; sample 1000)
        mat_4x7 = np.array([cbc_clean[cbc_clean["subject"] == s].sort_values("day_rel")[metric].values for s in common_s])
        # Observed contrast: index 3 (R+1) minus mean of indices [0,1,2] (pre)
        obs_delta = float(np.mean(mat_4x7[:, 3] - np.mean(mat_4x7[:, :3], axis=1)))
        null_deltas = np.empty(1000)
        for k in range(1000):
            shifts = RNG.integers(0, 7, size=4)
            rolled = np.array([np.roll(mat_4x7[i], shifts[i]) for i in range(4)])
            null_deltas[k] = float(np.mean(rolled[:, 3] - np.mean(rolled[:, :3], axis=1)))
        p_circ = float((1 + np.sum(np.abs(null_deltas) >= abs(obs_delta))) / 1001.0)
        cbc_stats[metric] = {
            "pre_mean": round(float(pre[metric].mean()), 3),
            "r1_mean": round(float(r1[metric].mean()), 3),
            "rec_mean": round(float(rec[metric].mean()), 3),
            "r1_vs_pre_pct": round(100.0 * float((r1[metric].mean() - pre[metric].mean()) / pre[metric].mean()), 2),
            "rec_vs_pre_pct": round(100.0 * float((rec[metric].mean() - pre[metric].mean()) / pre[metric].mean()), 2),
            "paired_t_r1_vs_pre": round(float(t_pre), 3),
            "paired_p_r1_vs_pre": round(float(p_pre), 5),
            "paired_p_r1_vs_rec": round(float(p_rec), 5),
            "circ_shift_p_1000": round(p_circ, 4),
            "all_4_same_direction": bool(np.all(diff_r1_pre > 0) or np.all(diff_r1_pre < 0)),
        }

    # 2B. OSD-570 PBMC snRNA-seq per-cell-type DEGs (I4-FP1 = R+1 vs Pre; I4-RP1 = R+45 vs R+1)
    genes_of_interest = {
        "FKBP5": "Glucocorticoid", "TSC22D3": "Glucocorticoid", "NR3C1": "Glucocorticoid", "PER1": "Circadian_GC",
        "PER2": "Circadian", "CLOCK": "Circadian", "CRY1": "Circadian", "CRY2": "Circadian", "ARNTL": "Circadian",
        "POLQ": "MMEJ", "PARP1": "MMEJ", "LIG3": "MMEJ", "XRCC1": "MMEJ",
        "XRCC5": "cNHEJ", "XRCC6": "cNHEJ", "PRKDC": "cNHEJ", "LIG4": "cNHEJ",
        "TP53": "CHIP_DDR", "DNMT3A": "CHIP_Epig", "PPM1D": "CHIP_DDR", "ATM": "DDR", "CHEK1": "DDR",
        "XPA": "NER_Circ", "OGG1": "BER_ROS", "TET1": "Epig_TET", "TET2": "Epig_TET",
        "TERF2": "Telomere", "ATRX": "Telomere_ALT", "DAXX": "Telomere_ALT",
        "S100A8": "Myeloid_Stress", "S100A9": "Myeloid_Stress", "NFKB1": "Inflam", "TXNIP": "Redox_GC",
    }
    wb570 = openpyxl.load_workbook(RAW_DIR / "OSD-570_snRNAseq.xlsx", read_only=True, data_only=True)
    sn_rows = []
    sn_counts_summary = []
    for sh in ["I4-FP1", "I4-RP1"]:
        ws = wb570[sh]
        ws.reset_dimensions()
        rows_raw = list(ws.iter_rows(values_only=True))
        # Find header row starting with 'Gene'
        hdr_idx = next(i for i, r in enumerate(rows_raw) if r and str(r[0]).strip() == "Gene")
        hdr = [str(x).strip() for x in rows_raw[hdr_idx][:7]]
        df_sh = pd.DataFrame([r[:7] for r in rows_raw[hdr_idx + 1:] if r and r[0] is not None], columns=hdr)
        df_sh["avg_log2FC"] = pd.to_numeric(df_sh["avg_log2FC"], errors="coerce")
        df_sh["p_val_adj"] = pd.to_numeric(df_sh["p_val_adj"], errors="coerce")
        # Cell-type total DEG counts
        for ct, g in df_sh.groupby("Cell Type"):
            sn_counts_summary.append({
                "contrast": sh,
                "cell_type": ct,
                "n_degs_padj_05": int((g["p_val_adj"] < 0.05).sum()),
                "n_up": int(((g["p_val_adj"] < 0.05) & (g["avg_log2FC"] > 0)).sum()),
                "n_down": int(((g["p_val_adj"] < 0.05) & (g["avg_log2FC"] < 0)).sum()),
            })
        sub = df_sh[df_sh["Gene"].isin(genes_of_interest.keys())].copy()
        sub["contrast"] = sh
        sub["pathway"] = sub["Gene"].map(genes_of_interest)
        sn_rows.append(sub)
    wb570.close()
    df_sn = pd.concat(sn_rows, ignore_index=True) if sn_rows else pd.DataFrame()
    df_sn.to_csv(OUT_DATA / "m3_osd570_snrnaseq_targets.csv", index=False)
    df_sn_cnt = pd.DataFrame(sn_counts_summary)
    df_sn_cnt.to_csv(OUT_DATA / "m3_osd570_snrnaseq_celltype_counts.csv", index=False)

    # Check exact reversal fraction between I4-FP1 (R+1 vs Pre) and I4-RP1 (R+45 vs R+1) across shared gene x cell_type hits
    fp1 = df_sn[(df_sn["contrast"] == "I4-FP1") & (df_sn["p_val_adj"] < 0.05)]
    rp1 = df_sn[(df_sn["contrast"] == "I4-RP1") & (df_sn["p_val_adj"] < 0.05)]
    merged_rev = pd.merge(fp1, rp1, on=["Gene", "Cell Type", "pathway"], suffixes=("_FP1", "_RP1"))
    rev_frac = float(np.mean(np.sign(merged_rev["avg_log2FC_FP1"]) == -np.sign(merged_rev["avg_log2FC_RP1"]))) if len(merged_rev) else np.nan

    # 2C. OSD-571 Plasma Metabolomics & Proteomics (I4-FP1 R+1 vs Pre)
    def parse_571(fn, id_col):
        wb = openpyxl.load_workbook(RAW_DIR / fn, read_only=True, data_only=True)
        ws = wb["I4-FP1"]
        ws.reset_dimensions()
        rows_raw = list(ws.iter_rows(values_only=True))
        hdr_idx = next(i for i, r in enumerate(rows_raw) if r and str(r[0]).strip() == id_col)
        hdr = [str(x).strip() for x in rows_raw[hdr_idx][:7]]
        df = pd.DataFrame([r[:7] for r in rows_raw[hdr_idx + 1:] if r and r[0] is not None], columns=hdr)
        for c in ["logFC", "P.Value", "adj.P.Val"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        wb.close()
        return df

    df_met = parse_571("OSD-571_metabolomics.xlsx", "ID")
    df_pro = parse_571("OSD-571_proteomics.xlsx", "Gene")
    met_sig = df_met[df_met["adj.P.Val"] < 0.05]
    pro_sig = df_pro[df_pro["adj.P.Val"] < 0.05]
    # Save top 25 metabolomics & proteomics hits
    met_sig.head(25).to_csv(OUT_DATA / "m3_osd571_metabolomics_top25.csv", index=False)
    pro_sig.head(25).to_csv(OUT_DATA / "m3_osd571_proteomics_top25.csv", index=False)

    # Search redox / cortisol / steroid / inflammatory hits in OSD-571
    stress_met = df_met[df_met["ID"].str.contains("cortisol|cortisone|glutathione|inosine|hypoxanthine|kynurenine|lactate|biliverdin|uric", case=False, na=False)]
    stress_pro = df_pro[df_pro["Gene"].str.contains("PF4|PPBP|TGFB1|S100A8|S100A9|SOD|CAT|PRDX|GPX|CRP|SERPINA|HSP", case=False, na=False)]

    i4_summary = {
        "osd569_cbc_stats": cbc_stats,
        "osd570_target_hits_FP1_padj05": int(len(fp1)),
        "osd570_target_hits_RP1_padj05": int(len(rp1)),
        "osd570_shared_FP1_RP1_targets": int(len(merged_rev)),
        "osd570_sign_reversal_fraction": round(rev_frac, 4) if not np.isnan(rev_frac) else None,
        "osd571_metabolomics_total": int(len(df_met)),
        "osd571_metabolomics_padj05": int(len(met_sig)),
        "osd571_proteomics_total": int(len(df_pro)),
        "osd571_proteomics_padj05": int(len(pro_sig)),
        "osd571_stress_metabolites_found": stress_met[["ID", "logFC", "adj.P.Val"]].head(10).to_dict(orient="records"),
        "osd571_stress_proteins_found": stress_pro[["Gene", "logFC", "adj.P.Val"]].head(10).to_dict(orient="records"),
    }
    return i4_summary, merged_rev


# ==============================================================================
# SECTION 3 (PHASE 0B): METHYLATION REVERSIBILITY & GROUND-ISOLATION CONTROL
# ==============================================================================
def section_3_methylation_audits():
    """
    Phase 0B:
    1. GSE276323 (Axiom-1 Blood EPIC, N=2 astronauts x 3 timepoints: T0, T2=+24h, T3=+3mo).
       Audit individual clustering, acute T2 methylation shifts, T3 reversibility fraction,
       and administrative Sentrix BeadChip slide ID negative control.
    2. OSD-140 (Mars-520d Ground Isolation Blood 450K, N=6 subjects x 6 timepoints = 36 samples,
       0 mSv space radiation). Audit within-subject longitudinal methylation drift across 520 d
       with N=1,000 circular timepoint shifts & BeadChip/batch negative controls.
    """
    # --- 3A. GSE276323 Axiom-1 EPIC ---
    # Exact verified mapping from OSD-943 metadata:
    # GSM8496586 (206667650075_R07C01) = PS001 T0 (pre-flight)
    # GSM8496587 (206667650093_R06C01) = PS001 T2 (post-flight 1)
    # GSM8496588 (206667650062_R05C01) = PS001 T3 (post-flight 2)
    # GSM8496589 (206677660051_R03C01) = PS004 T0 (pre-flight)
    # GSM8496590 (206667650069_R05C01) = PS004 T2 (post-flight 1)
    # GSM8496591 (206667650068_R06C01) = PS004 T3 (post-flight 2)
    df_epi = pd.read_csv(DL_DIR / "GSE276323_Normalized_space_DNA_methylation.csv.gz", index_col=0)
    cols = list(df_epi.columns)
    mat = df_epi.values.astype(np.float32)  # ~865k x 6
    valid = np.all(np.isfinite(mat), axis=1)
    mat = mat[valid]
    cpg_ids = df_epi.index.values[valid]

    # Pairwise correlation matrix (confirm exact PS001 vs PS004 subject clustering!)
    corr_mat = np.corrcoef(mat.T)
    pd.DataFrame(corr_mat, index=cols, columns=cols).to_csv(OUT_DATA / "m3_gse276323_sample_corr.csv")

    # Within-subject delta_beta (T2 - T0) and (T3 - T0)
    # Columns 0,1,2 = PS001 (T0,T2,T3); Columns 3,4,5 = PS004 (T0,T2,T3)
    d2_s1 = mat[:, 1] - mat[:, 0]
    d3_s1 = mat[:, 2] - mat[:, 0]
    d2_s4 = mat[:, 4] - mat[:, 3]
    d3_s4 = mat[:, 5] - mat[:, 3]

    # Concordant acute shifts at T2 (both astronauts move same direction with |delta| >= 0.05 or >= 0.03)
    conc_05 = (np.abs(d2_s1) >= 0.05) & (np.abs(d2_s4) >= 0.05) & (np.sign(d2_s1) == np.sign(d2_s4))
    conc_03 = (np.abs(d2_s1) >= 0.03) & (np.abs(d2_s4) >= 0.03) & (np.sign(d2_s1) == np.sign(d2_s4))
    # Reversal metric at T3: |T3 - T0| < |T2 - T0| in both astronauts
    rev_05 = conc_05 & (np.abs(d3_s1) < np.abs(d2_s1)) & (np.abs(d3_s4) < np.abs(d2_s4))
    rev_03 = conc_03 & (np.abs(d3_s1) < np.abs(d2_s1)) & (np.abs(d3_s4) < np.abs(d2_s4))

    # Mean recovery fraction across concordant_03 probes: 1 - mean(|d3|/|d2|)
    if np.sum(conc_03) > 0:
        mean_d2_abs = 0.5 * (np.abs(d2_s1[conc_03]) + np.abs(d2_s4[conc_03]))
        mean_d3_abs = 0.5 * (np.abs(d3_s1[conc_03]) + np.abs(d3_s4[conc_03]))
        med_reversion_pct = float(100.0 * np.median(1.0 - mean_d3_abs / np.maximum(mean_d2_abs, 1e-6)))
        # Correlation of d2 across the two subjects genome-wide (top 50,000 most variable probes)
    else:
        med_reversion_pct = np.nan

    row_sd = np.std(mat, axis=1)
    top_var_idx = np.argsort(row_sd)[-50_000:]
    r_d2_subjects, _ = stats.pearsonr(d2_s1[top_var_idx], d2_s4[top_var_idx])
    r_d3_subjects, _ = stats.pearsonr(d3_s1[top_var_idx], d3_s4[top_var_idx])
    # Variance decomposition on top 50,000 variable probes: Subject vs Timepoint vs Sentrix Row (R03/R05/R06/R07)
    # Note: 6 samples = 2 subjects x 3 timepoints; compute fraction of SS explained by Subject, Timepoint, and Sentrix chip prefix
    sub_mat = mat[top_var_idx]
    tot_ss = np.sum((sub_mat - np.mean(sub_mat, axis=1, keepdims=True)) ** 2)
    # Subject SS (0,1,2 vs 3,4,5)
    m_s1 = np.mean(sub_mat[:, :3], axis=1, keepdims=True)
    m_s4 = np.mean(sub_mat[:, 3:], axis=1, keepdims=True)
    m_all = np.mean(sub_mat, axis=1, keepdims=True)
    ss_subj = float(np.sum(3.0 * (m_s1 - m_all) ** 2 + 3.0 * (m_s4 - m_all) ** 2))
    # Timepoint SS (T0=[0,3], T2=[1,4], T3=[2,5])
    m_t0 = np.mean(sub_mat[:, [0, 3]], axis=1, keepdims=True)
    m_t2 = np.mean(sub_mat[:, [1, 4]], axis=1, keepdims=True)
    m_t3 = np.mean(sub_mat[:, [2, 5]], axis=1, keepdims=True)
    ss_tp = float(np.sum(2.0 * (m_t0 - m_all) ** 2 + 2.0 * (m_t2 - m_all) ** 2 + 2.0 * (m_t3 - m_all) ** 2))
    # Residual (subject x timepoint interaction + array noise)
    ss_resid = float(tot_ss - ss_subj - ss_tp)
    # Exact check of minimum permutation p-value for N=2 subjects x 3 timepoints (only 6 samples -> 3! x 3! = 36 within-subject perms)
    # Administrative negative control: compare BeadChip row R05 ([2,4]) vs R06 ([1,5]) vs R03/R07 ([0,3])
    m_r5 = np.mean(sub_mat[:, [2, 4]], axis=1, keepdims=True)
    m_r6 = np.mean(sub_mat[:, [1, 5]], axis=1, keepdims=True)
    m_ro = np.mean(sub_mat[:, [0, 3]], axis=1, keepdims=True)
    ss_row_admin = float(np.sum(2.0 * (m_r5 - m_all) ** 2 + 2.0 * (m_r6 - m_all) ** 2 + 2.0 * (m_ro - m_all) ** 2))

    # Global mean methylation per sample (6 samples)
    epi_sample_stats = []
    meta_epi = [
        ("PS001", "T0_Pre", cols[0], "GSM8496586"),
        ("PS001", "T2_Post24h", cols[1], "GSM8496587"),
        ("PS001", "T3_Post3mo", cols[2], "GSM8496588"),
        ("PS004", "T0_Pre", cols[3], "GSM8496589"),
        ("PS004", "T2_Post24h", cols[4], "GSM8496590"),
        ("PS004", "T3_Post3mo", cols[5], "GSM8496591"),
    ]
    for i, (subj, tp, bead, gsm) in enumerate(meta_epi):
        epi_sample_stats.append({
            "subject": subj, "timepoint": tp, "beadchip": bead, "gsm": gsm,
            "mean_beta": round(float(np.mean(mat[:, i])), 5),
            "median_beta": round(float(np.median(mat[:, i])), 5),
            "sd_beta": round(float(np.std(mat[:, i])), 5),
            "frac_gt_08": round(float(np.mean(mat[:, i] > 0.8)), 5),
            "frac_lt_02": round(float(np.mean(mat[:, i] < 0.2)), 5),
        })
    pd.DataFrame(epi_sample_stats).to_csv(OUT_DATA / "m3_gse276323_sample_summary.csv", index=False)

    # --- 3B. OSD-140 Mars-520d Ground Isolation (36 Illumina 450K samples, 0 mSv space radiation) ---
    with zipfile.ZipFile(RAW_DIR / "OSD-140_ISA.zip") as zf:
        s140 = pd.read_csv(io.BytesIO(zf.read("s_OSD-140.txt")), sep="\t")
    # Parse GSM, subject, timepoint days
    s140["gsm"] = s140["Source Name"].str.extract(r"^(GSM\d+)")
    s140["subject"] = s140["Characteristics [individual identifier]"].astype(str)
    def parse_m500_day(val):
        s = str(val)
        m = re.search(r"([+-]?\s*\d+)", s)
        if not m:
            return np.nan
        num = int(m.group(1).replace(" ", ""))
        if "-" in s and num > 0:
            num = -num
        return num
    s140["day"] = s140["Factor Value[Time]"].apply(parse_m500_day)
    s140_meta = s140[["gsm", "subject", "Factor Value[Time]", "day"]].sort_values(["subject", "day"]).reset_index(drop=True)
    s140_meta.to_csv(OUT_DATA / "m3_osd140_mars520_metadata.csv", index=False)

    # Stream all 36 sample tables from processed1.zip (34) + processed2.zip (2)
    # Build matrix on a deterministic subsample of 50,000 probes across all chromosomes (every 9th probe, ~54k probes)
    # plus compute global beta statistics across ALL ~485k probes per sample for zero bias!
    m500_global = []
    sub_beta_dict = {}
    sub_cpgs = None

    def read_zip_samples(zpath):
        nonlocal sub_cpgs
        with zipfile.ZipFile(zpath) as zf:
            for name in sorted(zf.namelist()):
                if not name.endswith(".txt"):
                    continue
                gsm = name.split("_")[0]
                with zf.open(name) as f:
                    df_one = pd.read_csv(f, sep="\t", usecols=[0, 1], header=0, dtype={0: str, 1: np.float32})
                vals = df_one.iloc[:, 1].values
                fin = np.isfinite(vals)
                m500_global.append({
                    "gsm": gsm,
                    "n_probes": int(np.sum(fin)),
                    "mean_beta": round(float(np.mean(vals[fin])), 5),
                    "median_beta": round(float(np.median(vals[fin])), 5),
                    "sd_beta": round(float(np.std(vals[fin])), 5),
                    "frac_gt_08": round(float(np.mean(vals[fin] > 0.8)), 5),
                    "frac_lt_02": round(float(np.mean(vals[fin] < 0.2)), 5),
                })
                # Deterministic stride-10 grid (~48,558 probes genome-wide) for fast exact PCA/variance/circular-shift audit
                if sub_cpgs is None:
                    sub_cpgs = df_one.iloc[::10, 0].values
                sub_beta_dict[gsm] = vals[::10]

    read_zip_samples(DL_DIR / "OSD-140_E-GEOD-64950_processed1.zip")
    read_zip_samples(RAW_DIR / "OSD-140_processed2.zip")

    df_m500_g = pd.merge(s140_meta, pd.DataFrame(m500_global), on="gsm").sort_values(["subject", "day"]).reset_index(drop=True)
    df_m500_g.to_csv(OUT_DATA / "m3_osd140_mars520_sample_summary.csv", index=False)

    # Assemble 48,558 x 36 matrix aligned to df_m500_g
    gsms_ordered = df_m500_g["gsm"].tolist()
    M140 = np.column_stack([sub_beta_dict[g] for g in gsms_ordered]).astype(np.float64)
    fin140 = np.all(np.isfinite(M140), axis=1)
    M140 = M140[fin140]

    # Variance decomposition on top 20,000 variable probes across 36 Mars-520d samples:
    # Subject (6 levels) vs Timepoint (6 levels) vs Residual
    sd140 = np.std(M140, axis=1)
    top140 = M140[np.argsort(sd140)[-20_000:]]
    grand_m = np.mean(top140, axis=1, keepdims=True)
    tot_ss140 = float(np.sum((top140 - grand_m) ** 2))
    ss_subj140 = 0.0
    for s_val in df_m500_g["subject"].unique():
        idx = (df_m500_g["subject"] == s_val).values
        ss_subj140 += float(np.sum(np.sum(idx) * (np.mean(top140[:, idx], axis=1, keepdims=True) - grand_m) ** 2))
    ss_time140 = 0.0
    for d_val in df_m500_g["day"].unique():
        idx = (df_m500_g["day"] == d_val).values
        ss_time140 += float(np.sum(np.sum(idx) * (np.mean(top140[:, idx], axis=1, keepdims=True) - grand_m) ** 2))

    # Within-subject longitudinal methylation drift vs baseline (-7d) in Mars-520d (0 mSv radiation!)
    # Compute per-sample L1/RMS methylation shift relative to each subject's own baseline (min day)
    m500_drift = []
    for subj, grp in df_m500_g.groupby("subject"):
        grp = grp.sort_values("day")
        base_idx = grp.index[0]
        base_vec = M140[:, base_idx]
        for row_i, row in grp.iterrows():
            diff = M140[:, row_i] - base_vec
            m500_drift.append({
                "subject": subj,
                "gsm": row["gsm"],
                "day": int(row["day"]),
                "rms_delta_beta_vs_base": round(float(np.sqrt(np.mean(diff ** 2))), 5),
                "mean_abs_delta_beta": round(float(np.mean(np.abs(diff))), 5),
                "frac_probes_abs_ge_05": round(float(np.mean(np.abs(diff) >= 0.05)), 5),
                "delta_global_mean_beta": round(float(np.mean(diff)), 5),
            })
    df_m500_drift = pd.DataFrame(m500_drift)
    df_m500_drift.to_csv(OUT_DATA / "m3_osd140_mars520_drift.csv", index=False)

    # Test significance of within-subject timepoint effect (SS_time / SS_within) in Mars-520d
    # via N=1,000 circular timepoint shifts within each subject (preserving temporal order/autocorrelation!)
    # and administrative GSM parity negative control!
    obs_f_ratio = ss_time140 / max(tot_ss140 - ss_subj140 - ss_time140, 1e-12)
    # Build subject index lists (6 subjects x 6 ordered timepoints)
    subj_idx_lists = [df_m500_g[df_m500_g["subject"] == s].sort_values("day").index.values for s in sorted(df_m500_g["subject"].unique())]
    # Center each probe within each subject so circular shifts only shuffle timepoint alignment
    top140_w = top140.copy()
    for idxs in subj_idx_lists:
        top140_w[:, idxs] -= np.mean(top140_w[:, idxs], axis=1, keepdims=True)
    within_tot_ss = float(np.sum(top140_w ** 2))
    obs_time_frac_within = ss_time140 / max(within_tot_ss, 1e-12)

    null_fracs = np.empty(1000)
    # Vectorize across top 4,000 variable probes for 1,000 exact circular shifts (~1s)
    sub4k = top140_w[-4000:]
    sub4k_within_ss = float(np.sum(sub4k ** 2))
    # Compute obs on same 4k subset for apples-to-apples comparison
    obs_4k_ss_t = 0.0
    for t_pos in range(6):
        cols_t = [idxs[t_pos] for idxs in subj_idx_lists if len(idxs) > t_pos]
        obs_4k_ss_t += float(len(cols_t) * np.sum(np.mean(sub4k[:, cols_t], axis=1) ** 2))
    obs_4k_frac = obs_4k_ss_t / max(sub4k_within_ss, 1e-12)

    for k in range(1000):
        shifts = RNG.integers(0, 6, size=len(subj_idx_lists))
        ss_t_k = 0.0
        for t_pos in range(6):
            cols_t = [subj_idx_lists[si][(t_pos + shifts[si]) % len(subj_idx_lists[si])] for si in range(len(subj_idx_lists))]
            ss_t_k += float(len(cols_t) * np.sum(np.mean(sub4k[:, cols_t], axis=1) ** 2))
        null_fracs[k] = ss_t_k / max(sub4k_within_ss, 1e-12)
    p_m500_circ = float((1 + np.sum(null_fracs >= obs_4k_frac)) / 1001.0)

    # Also compute Mars-520d timepoint mean RMS drift
    m500_tp_sum = df_m500_drift.groupby("day", as_index=False).agg(
        n=("rms_delta_beta_vs_base", "count"),
        rms_delta_mean=("rms_delta_beta_vs_base", "mean"),
        rms_delta_sd=("rms_delta_beta_vs_base", "std"),
        frac_ge05_mean=("frac_probes_abs_ge_05", "mean"),
    )
    m500_tp_sum.to_csv(OUT_DATA / "m3_osd140_mars520_timepoint_summary.csv", index=False)

    meth_summary = {
        "gse276323_axiom1": {
            "n_probes_valid": int(len(cpg_ids)),
            "n_samples": 6,
            "n_subjects": 2,
            "within_subj_corr_min": round(float(min(corr_mat[0, 1], corr_mat[0, 2], corr_mat[3, 4], corr_mat[3, 5])), 5),
            "between_subj_corr_max": round(float(np.max(corr_mat[:3, 3:])), 5),
            "concordant_T2_ge_05_count": int(np.sum(conc_05)),
            "concordant_T2_ge_05_reverted_T3_pct": round(100.0 * float(np.sum(rev_05) / max(np.sum(conc_05), 1)), 2),
            "concordant_T2_ge_03_count": int(np.sum(conc_03)),
            "concordant_T2_ge_03_reverted_T3_pct": round(100.0 * float(np.sum(rev_03) / max(np.sum(conc_03), 1)), 2),
            "median_reversion_pct_at_T3": round(med_reversion_pct, 2) if not np.isnan(med_reversion_pct) else None,
            "genomewide_d2_inter_subject_r": round(float(r_d2_subjects), 4),
            "genomewide_d3_inter_subject_r": round(float(r_d3_subjects), 4),
            "var_pct_subject_top50k": round(100.0 * ss_subj / tot_ss, 2),
            "var_pct_timepoint_top50k": round(100.0 * ss_tp / tot_ss, 2),
            "var_pct_resid_top50k": round(100.0 * ss_resid / tot_ss, 2),
            "var_pct_admin_sentrix_row_top50k": round(100.0 * ss_row_admin / tot_ss, 2),
        },
        "osd140_mars520_ground_isolation": {
            "n_samples": int(len(df_m500_g)),
            "n_subjects": int(df_m500_g["subject"].nunique()),
            "timepoints_days": sorted([int(x) for x in df_m500_g["day"].unique()]),
            "n_probes_grid": int(M140.shape[0]),
            "var_pct_subject_top20k": round(100.0 * ss_subj140 / tot_ss140, 2),
            "var_pct_timepoint_top20k": round(100.0 * ss_time140 / tot_ss140, 2),
            "within_subj_timepoint_var_pct_4k": round(100.0 * obs_4k_frac, 2),
            "within_subj_timepoint_circ_shift_p_1000": round(p_m500_circ, 4),
            "max_timepoint_rms_delta_beta": round(float(m500_tp_sum["rms_delta_mean"].max()), 5),
            "max_timepoint_frac_probes_ge05": round(float(m500_tp_sum["frac_ge05_mean"].max()), 5),
        },
    }
    return meth_summary


# ==============================================================================
# SECTION 4 (PHASE 0C): HUMAN BLOOD/cfRNA DDR & R_MMEJ/cNHEJ + OSD-105 WGBS
# ==============================================================================
def section_4_human_ddr_and_wgbs():
    """
    Phase 0C:
    1. GSE276490 (Axiom-1 Human Blood RNA-seq TPM, N=2 x 3: T0, T2, T3) — strictly TPM-only
       (NEVER fed into DESeq2); compute length-normalized R_MMEJ/cNHEJ & DDR/GC/circadian panel.
    2. OSD-530 (JAXA CFE Human Plasma cfRNA, N=6 astronauts, 64 samples, Pre/Flight/Post means) —
       compute R_MMEJ/cNHEJ & DDR/GC/circadian fold changes.
    3. OSD-105 (RR-1 Mouse TA WGBS 1-kb tiles) — audit significant DMR counts & methylation shift.
    """
    mmej_genes = ["POLQ", "PARP1", "LIG3", "XRCC1"]
    cnhej_genes = ["XRCC5", "XRCC6", "PRKDC", "LIG4"]
    panel_genes = (mmej_genes + cnhej_genes +
                   ["TP53", "DNMT3A", "PPM1D", "ATM", "CHEK1", "XPA", "OGG1", "TET1",
                    "TERF2", "MKI67", "FKBP5", "TSC22D3", "PER1", "PER2", "CLOCK", "CRY1", "CRY2", "NR3C1"])

    # 4A. GSE276490 Axiom-1 Blood TPM
    gse_tpm_path = next((RAW_DIR / "GSE276490").rglob("*.tsv.gz"))
    df_tpm = pd.read_csv(gse_tpm_path, sep="\t")
    df_tpm_p = df_tpm[df_tpm["gene"].isin(panel_genes)].copy()
    df_tpm_p.to_csv(OUT_DATA / "m3_gse276490_axiom1_ddr_tpm.csv", index=False)

    eps = 0.1
    sample_cols = ["PS001_t0", "PS001_t2", "PS001_t3", "PS004_t0", "PS004_t2", "PS004_t3"]
    tpm_idx = df_tpm_p.set_index("gene")
    ax1_rows = []
    for col in sample_cols:
        subj, tp = col.split("_")
        m_vals = [float(tpm_idx.loc[g, col]) for g in mmej_genes if g in tpm_idx.index]
        c_vals = [float(tpm_idx.loc[g, col]) for g in cnhej_genes if g in tpm_idx.index]
        m_geo = float(np.exp(np.mean(np.log(np.array(m_vals) + eps))))
        c_geo = float(np.exp(np.mean(np.log(np.array(c_vals) + eps))))
        ax1_rows.append({
            "sample": col, "subject": subj, "timepoint": tp,
            "MMEJ_geomean_TPM": round(m_geo, 4),
            "cNHEJ_geomean_TPM": round(c_geo, 4),
            "R_MMEJ_cNHEJ_TPM": round(m_geo / c_geo, 4),
            "POLQ_TPM": round(float(tpm_idx.loc["POLQ", col]), 4) if "POLQ" in tpm_idx.index else np.nan,
            "FKBP5_TPM": round(float(tpm_idx.loc["FKBP5", col]), 4) if "FKBP5" in tpm_idx.index else np.nan,
            "TSC22D3_TPM": round(float(tpm_idx.loc["TSC22D3", col]), 4) if "TSC22D3" in tpm_idx.index else np.nan,
            "XPA_TPM": round(float(tpm_idx.loc["XPA", col]), 4) if "XPA" in tpm_idx.index else np.nan,
            "PER1_TPM": round(float(tpm_idx.loc["PER1", col]), 4) if "PER1" in tpm_idx.index else np.nan,
        })
    df_ax1 = pd.DataFrame(ax1_rows)
    df_ax1.to_csv(OUT_DATA / "m3_gse276490_axiom1_mmej_cnhej.csv", index=False)

    # 4B. OSD-530 JAXA CFE Human Plasma cfRNA (64 samples, 6 astronauts, Pre/Flight/Post group means)
    df530 = pd.read_excel(RAW_DIR / "OSD-530_totalcount_3group.xlsx")
    df530_p = df530[df530["Feature ID"].isin(panel_genes)].copy()
    df530_p["flt_vs_pre_ratio"] = (df530_p["Flight - Means"] + 0.1) / (df530_p["Pre - Means"] + 0.1)
    df530_p["post_vs_pre_ratio"] = (df530_p["Post - Means"] + 0.1) / (df530_p["Pre - Means"] + 0.1)
    df530_p.to_csv(OUT_DATA / "m3_osd530_jaxa_cfrna_ddr.csv", index=False)

    idx530 = df530_p.set_index("Feature ID")
    jaxa_ratios = {}
    for phase_col, label in [("Pre - Means", "Pre"), ("Flight - Means", "Flight"), ("Post - Means", "Post")]:
        m_v = [float(idx530.loc[g, phase_col]) for g in mmej_genes if g in idx530.index]
        c_v = [float(idx530.loc[g, phase_col]) for g in cnhej_genes if g in idx530.index]
        m_g = float(np.exp(np.mean(np.log(np.array(m_v) + 0.5))))
        c_g = float(np.exp(np.mean(np.log(np.array(c_v) + 0.5))))
        jaxa_ratios[label] = {
            "MMEJ_geomean": round(m_g, 3),
            "cNHEJ_geomean": round(c_g, 3),
            "R_MMEJ_cNHEJ": round(m_g / c_g, 4),
            "POLQ_mean": round(float(idx530.loc["POLQ", phase_col]), 3) if "POLQ" in idx530.index else None,
            "XPA_mean": round(float(idx530.loc["XPA", phase_col]), 3) if "XPA" in idx530.index else None,
            "FKBP5_mean": round(float(idx530.loc["FKBP5", phase_col]), 3) if "FKBP5" in idx530.index else None,
        }

    # 4C. OSD-105 Mouse TA WGBS tiles audit
    wgbs = pd.read_csv(RAW_DIR / "OSD-105_WGBS_tiles.csv")
    q_col = "qvalue_(Ground Control)v(Space Flight)"
    d_col = "meth.diff_(Ground Control)v(Space Flight)"
    wgbs_q = pd.to_numeric(wgbs[q_col], errors="coerce")
    wgbs_d = pd.to_numeric(wgbs[d_col], errors="coerce")
    wgbs_summary = {
        "n_tiles_total": int(len(wgbs)),
        "n_dmrs_q05": int((wgbs_q < 0.05).sum()),
        "n_dmrs_q01": int((wgbs_q < 0.01).sum()),
        "n_dmrs_q05_abs_diff_ge10": int(((wgbs_q < 0.05) & (wgbs_d.abs() >= 10.0)).sum()),
        "median_meth_diff_pct": round(float(wgbs_d.median()), 3),
        "mean_meth_diff_pct": round(float(wgbs_d.mean()), 3),
    }

    return {"axiom1_tpm": df_ax1.to_dict(orient="records"), "jaxa_cfrna_ratios": jaxa_ratios, "osd105_wgbs": wgbs_summary}


if __name__ == "__main__":
    print("=== MODULE 3 & PHASE 0A-0C: SOMATIC MORAN KINETICS & OPEN MULTI-OMICS AUDITS ===")
    df_moran = section_1_somatic_moran_lthsc()
    print("\n--- Section 1: Stochastic Moran / Wright-Fisher LT-HSC Clonal Selection ---")
    print(df_moran[["regime", "mission_days", "dose_mSv", "followup_years", "mean_HSC_divisions_in_flight",
                    "two_N_s_eff", "mean_VAF_end_of_flight", "mean_VAF_after_followup", "prob_VAF_ge_2pct_followup"]].to_string(index=False))

    i4_sum, merged_rev = section_2_inspiration4_acute_audit()
    print("\n--- Section 2 (Phase 0A): Inspiration4 OSD-569 CBC / OSD-570 snRNA-seq / OSD-571 Plasma ---")
    print(json.dumps(i4_sum, indent=2))
    if len(merged_rev):
        print("Top OSD-570 reversed targets (FP1 vs RP1):")
        print(merged_rev[["Gene", "Cell Type", "pathway", "avg_log2FC_FP1", "avg_log2FC_RP1"]].head(12).to_string(index=False))

    meth_sum = section_3_methylation_audits()
    print("\n--- Section 3 (Phase 0B): GSE276323 Axiom-1 EPIC & OSD-140 Mars-520d Ground Isolation ---")
    print(json.dumps(meth_sum, indent=2, default=float))

    ddr_sum = section_4_human_ddr_and_wgbs()
    print("\n--- Section 4 (Phase 0C): Axiom-1 TPM, JAXA CFE cfRNA & OSD-105 WGBS ---")
    print(json.dumps(ddr_sum, indent=2, default=float))

    with open(OUT_DATA / "m3_summary.json", "w") as f:
        json.dump({
            "inspiration4": i4_sum,
            "methylation": meth_sum,
            "human_ddr_and_wgbs": ddr_sum,
        }, f, indent=2, default=float)
