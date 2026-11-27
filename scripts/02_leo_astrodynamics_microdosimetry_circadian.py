#!/usr/bin/env python3
"""
Module 2: LEO Astrodynamics, Track-Structure Poisson Microdosimetry,
Live NASA ISS J2000 Ephemeris SAA Clustering (parameterized IGRF-13 eccentric dipole +
exponential inner-belt envelopes), Coupled Circadian DDR Gating ODE (true UTC clock alignment,
primary entrained 24.0 h period + 24.2 h free-running sensitivity), NOAA SWPC / NASA OMNI2
Solar-Wind Parker Convection (with separate AR(1) red-noise Bartels spectral test and
Fourier/circular-shift cross-correlation test), and Relativistic Time Equivalence.
"""
import datetime as dt
import json
import math
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal, stats

SEED = 20261127
RNG = np.random.default_rng(SEED)

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = Path(os.environ.get("SPACEFLIGHT_RAW_DIR", str(REPO_ROOT / "raw_data")))
OUT_DATA = REPO_ROOT / "data"
OUT_DATA.mkdir(parents=True, exist_ok=True)

# Constants
C_LIGHT = 299792458.0          # m/s
GM_EARTH = 3.986004418e14      # m^3/s^2
R_EARTH_M = 6371000.0          # mean spherical Earth radius (m)


def section_1_poisson_microdosimetry():
    """Exact Poisson nuclear track-hit statistics across LEO mission timescales."""
    D_day_uGy = 400.0  # typical ISS absorbed dose rate (uGy/d)
    T_orb_min = 92.8
    orbits_per_day = 1440.0 / T_orb_min  # 15.51724
    D_orb_Gy = (D_day_uGy * 1e-6) / orbits_per_day  # 2.5778e-5 Gy/orbit

    d_nuc_um = 8.0
    A_nuc_um2 = math.pi * (d_nuc_um / 2.0) ** 2  # 50.2655 um^2

    # Particle populations:
    # 1a. Upper-bound low-LET proton reference (100% of 400 uGy/d at L = 1.0 keV/um)
    # 1b. Partitioned 95% low-LET protons (380 uGy/d at L = 1.0 keV/um) + 5% high-LET HZE (20 uGy/d at L = 150 keV/um)
    n_bar_p_orb_100 = (A_nuc_um2 * D_orb_Gy) / (0.160218 * 1.0)
    n_bar_p_orb_95 = (A_nuc_um2 * (0.95 * D_orb_Gy)) / (0.160218 * 1.0)
    n_bar_hze_orb = (A_nuc_um2 * (0.05 * D_orb_Gy)) / (0.160218 * 150.0)

    mean_wait_p100_days = (1.0 / n_bar_p_orb_100) / orbits_per_day
    mean_wait_p95_days = (1.0 / n_bar_p_orb_95) / orbits_per_day
    mean_wait_hze_years = ((1.0 / n_bar_hze_orb) / orbits_per_day) / 365.25

    durations = [
        ("1 ISS orbit (92.8 min)", 1.0 / orbits_per_day),
        ("1 SAA diurnal window (8 h)", 8.0 / 24.0),
        ("1 day (24 h)", 1.0),
        ("Inspiration4 (3 d)", 3.0),
        ("Axiom-2 (8 d)", 8.0),
        ("Space Shuttle median (12 d)", 12.0),
        ("Axiom-1 (17 d)", 17.0),
        ("RR-1 Mouse (34 d)", 34.0),
        ("ISS Expedition (180 d)", 180.0),
        ("NASA Twins (340 d)", 340.0),
        ("Mars round-trip (1000 d)", 1000.0),
        ("10-year career (3652 d)", 3652.5),
    ]
    rows = []
    for label, days in durations:
        orbs = days * orbits_per_day
        lam_p100 = n_bar_p_orb_100 * orbs
        lam_p95 = n_bar_p_orb_95 * orbs
        lam_hze = n_bar_hze_orb * orbs
        rows.append({
            "mission_regime": label,
            "duration_days": round(days, 4),
            "orbits": round(orbs, 2),
            "mean_proton_hits": lam_p100,
            "P_zero_proton_hits": math.exp(-lam_p100),
            "P_at_least_1_proton_hit": 1.0 - math.exp(-lam_p100),
            "mean_proton_hits_95pct_partition": lam_p95,
            "P_at_least_1_proton_hit_95pct": 1.0 - math.exp(-lam_p95),
            "mean_HZE_hits": lam_hze,
            "P_zero_HZE_hits": math.exp(-lam_hze),
            "P_at_least_1_HZE_hit": 1.0 - math.exp(-lam_hze),
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DATA / "m2_poisson_microdosimetry.csv", index=False)
    summary = {
        "D_day_uGy": D_day_uGy,
        "D_orbit_uGy": round(D_orb_Gy * 1e6, 3),
        "A_nuc_um2": round(A_nuc_um2, 3),
        "n_bar_proton_per_orbit": round(n_bar_p_orb_100, 6),
        "P0_proton_per_orbit_pct": round(100.0 * math.exp(-n_bar_p_orb_100), 4),
        "mean_days_per_proton_hit": round(mean_wait_p100_days, 3),
        "n_bar_proton_95pct_per_orbit": round(n_bar_p_orb_95, 6),
        "mean_days_per_proton_95pct_hit": round(mean_wait_p95_days, 3),
        "n_bar_HZE_per_orbit": n_bar_hze_orb,
        "mean_years_per_HZE_hit": round(mean_wait_hze_years, 2),
    }
    return summary, df


def j2000_to_geodetic_and_saa(oem_path):
    """
    Parse live NASA ISS J2000 OEM state vectors, rotate to ECEF via IAU-1982 GMST,
    and evaluate a parameterized IGRF-13 eccentric-dipole magnetic field and exponential
    SAA trapped-proton dose-rate envelopes calibrated to 400 uGy/d orbital average.
    Preserves true UTC clock hours from the OEM epoch (not elapsed hours from noon).
    """
    times = []
    pos_km = []
    vel_kms = []
    with open(oem_path) as f:
        for line in f:
            s = line.strip()
            if not s or not s[0].isdigit() or "T" not in s[:15]:
                continue
            parts = s.split()
            if len(parts) < 7:
                continue
            try:
                t = dt.datetime.fromisoformat(parts[0])
                x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                vx, vy, vz = float(parts[4]), float(parts[5]), float(parts[6])
                times.append(t)
                pos_km.append((x, y, z))
                vel_kms.append((vx, vy, vz))
            except Exception:
                continue

    pos_km = np.array(pos_km)
    vel_kms = np.array(vel_kms)
    t0 = times[0]
    epoch_utc_h = t0.hour + t0.minute / 60.0 + t0.second / 3600.0 + t0.microsecond / 3.6e9
    t_hours = np.array([(t - t0).total_seconds() / 3600.0 for t in times])
    utc_clock_h = (epoch_utc_h + t_hours) % 24.0

    # Compute Greenwich Mean Sidereal Time (IAU 1982 / Vallado) to rotate J2000 ECI -> ECEF
    j2000_epoch = dt.datetime(2000, 1, 1, 12, 0, 0)
    d_ut1 = np.array([(t - j2000_epoch).total_seconds() / 86400.0 for t in times])
    T_ut1 = d_ut1 / 36525.0
    gmst_deg = (280.46061837 + 360.98564736629 * d_ut1 + 0.000387933 * T_ut1**2 - (T_ut1**3) / 38710000.0) % 360.0
    gmst_rad = np.deg2rad(gmst_deg)

    c_g, s_g = np.cos(gmst_rad), np.sin(gmst_rad)
    x_ecef = c_g * pos_km[:, 0] + s_g * pos_km[:, 1]
    y_ecef = -s_g * pos_km[:, 0] + c_g * pos_km[:, 1]
    z_ecef = pos_km[:, 2]

    r_norm_km = np.linalg.norm(pos_km, axis=1)
    v_norm_kms = np.linalg.norm(vel_kms, axis=1)
    lon_deg = np.rad2deg(np.arctan2(y_ecef, x_ecef))
    lat_deg = np.rad2deg(np.arcsin(np.clip(z_ecef / r_norm_km, -1.0, 1.0)))
    alt_km = r_norm_km - 6371.0

    # Geomagnetic latitude (IGRF-13 dipole pole: 80.7 N, 72.7 W = -72.7 deg)
    pole_lat = math.radians(80.7)
    pole_lon = math.radians(-72.7)
    lat_r = np.deg2rad(lat_deg)
    lon_r = np.deg2rad(lon_deg)
    sin_lam_m = np.sin(lat_r) * math.sin(pole_lat) + np.cos(lat_r) * math.cos(pole_lat) * np.cos(lon_r - pole_lon)
    lam_m = np.arcsin(np.clip(sin_lam_m, -1.0, 1.0))
    Rc_GV = 14.9 * ((6371.0 / r_norm_km) ** 2) * (np.cos(lam_m) ** 4)

    # Parameterized IGRF-13 eccentric-dipole magnetic field intensity B(r) in ECEF (uT)
    B0_uT = 30.2
    off_km = 552.0
    off_lat = math.radians(18.3)
    off_lon = math.radians(147.8)
    x0 = off_km * math.cos(off_lat) * math.cos(off_lon)
    y0 = off_km * math.cos(off_lat) * math.sin(off_lon)
    z0 = off_km * math.sin(off_lat)

    dx = x_ecef - x0
    dy = y_ecef - y0
    dz = z_ecef - z0
    r_ecc = np.sqrt(dx**2 + dy**2 + dz**2)

    mx = math.cos(pole_lat) * math.cos(pole_lon)
    my = math.cos(pole_lat) * math.sin(pole_lon)
    mz = math.sin(pole_lat)
    sin_lam_ecc = np.clip((dx * mx + dy * my + dz * mz) / r_ecc, -1.0, 1.0)
    B_uT = B0_uT * ((6371.0 / r_ecc) ** 3) * np.sqrt(1.0 + 3.0 * (sin_lam_ecc ** 2))

    # Parameterized exponential SAA trapped-proton envelopes under two shielding contours:
    #   (a) Outer fringe (B <= 22.5 uT)
    #   (b) Shielded inner-belt core (B <= 20.6 uT)
    B_min = float(np.min(B_uT))
    B_saa_cut = 22.5
    in_saa = (B_uT <= B_saa_cut) & (lat_deg < 5.0) & (lon_deg > -105.0) & (lon_deg < 25.0)
    saa_envelope = np.where(in_saa, np.exp(-(B_uT - B_min) / 0.85) - np.exp(-(B_saa_cut - B_min) / 0.85), 0.0)
    saa_envelope = np.maximum(0.0, saa_envelope)

    B_core_cut = 20.6
    in_saa_core = (B_uT <= B_core_cut) & (lat_deg < 5.0) & (lon_deg > -105.0) & (lon_deg < 25.0)
    saa_core_env = np.where(in_saa_core, np.exp(-(B_uT - B_min) / 0.55) - np.exp(-(B_core_cut - B_min) / 0.55), 0.0)
    saa_core_env = np.maximum(0.0, saa_core_env)

    # GCR baseline (~160-200 uGy/d modulated by Stormer Rc) + calibrated SAA trapped-proton envelope
    dose_gcr_uGy_h = 4.8 + 8.2 * np.maximum(0.0, 1.0 - Rc_GV / 14.5) ** 1.5
    # Exact trapezoidal time-weighted mean (handles non-uniform OEM spacing cleanly)
    span_h = float(t_hours[-1] - t_hours[0])
    mean_gcr = float(np.trapezoid(dose_gcr_uGy_h, t_hours) / span_h)
    target_mean_uGy_h = 400.0 / 24.0
    saa_scale = (target_mean_uGy_h - mean_gcr) / max(float(np.trapezoid(saa_envelope, t_hours) / span_h), 1e-12)
    dose_saa_uGy_h = saa_envelope * saa_scale
    dose_tot_uGy_h = dose_gcr_uGy_h + dose_saa_uGy_h

    saa_core_scale = (target_mean_uGy_h - mean_gcr) / max(float(np.trapezoid(saa_core_env, t_hours) / span_h), 1e-12)
    dose_saa_core_uGy_h = saa_core_env * saa_core_scale
    dose_tot_core_uGy_h = dose_gcr_uGy_h + dose_saa_core_uGy_h

    # Relativistic proper-time rate at every OEM timestamp (exact SR + GR)
    v_ms = v_norm_kms * 1000.0
    r_m = r_norm_km * 1000.0
    sr_frac = -0.5 * (v_ms / C_LIGHT) ** 2
    gr_frac = (GM_EARTH / (C_LIGHT ** 2)) * (1.0 / R_EARTH_M - 1.0 / r_m)
    net_frac = sr_frac + gr_frac
    sr_us_day = float(np.trapezoid(sr_frac, t_hours) / span_h * 86400.0 * 1e6)
    gr_us_day = float(np.trapezoid(gr_frac, t_hours) / span_h * 86400.0 * 1e6)
    net_us_day = float(np.trapezoid(net_frac, t_hours) / span_h * 86400.0 * 1e6)

    df_eph = pd.DataFrame({
        "utc": [t.isoformat() for t in times],
        "t_hours": t_hours,
        "utc_clock_h": utc_clock_h,
        "lat_deg": lat_deg,
        "lon_deg": lon_deg,
        "alt_km": alt_km,
        "v_kms": v_norm_kms,
        "mag_lat_deg": np.rad2deg(lam_m),
        "B_ecc_uT": B_uT,
        "Rc_GV": Rc_GV,
        "in_saa": in_saa.astype(int),
        "in_saa_core": in_saa_core.astype(int),
        "dose_gcr_uGy_h": dose_gcr_uGy_h,
        "dose_saa_uGy_h": dose_saa_uGy_h,
        "dose_tot_uGy_h": dose_tot_uGy_h,
        "dose_saa_core_uGy_h": dose_saa_core_uGy_h,
        "dose_tot_core_uGy_h": dose_tot_core_uGy_h,
    })

    # Quantify daily SAA clustering across full 24-h spans using true UTC clock hours and deterministic tie-breaking
    df_eph["day_idx"] = np.floor(df_eph["t_hours"] / 24.0).astype(int)
    daily_rows = []
    for d_idx, grp in df_eph.groupby("day_idx"):
        if len(grp) < 300:
            continue
        def count_passes(flag):
            st = np.where((flag[1:] == 1) & (flag[:-1] == 0))[0] + 1
            if flag[0] == 1:
                st = np.r_[0, st]
            return len(st)
        n_passes = count_passes(grp["in_saa"].values)
        n_passes_core = count_passes(grp["in_saa_core"].values)
        hrs_utc = grp["utc_clock_h"].values
        saa_d = grp["dose_saa_uGy_h"].values
        saa_c = grp["dose_saa_core_uGy_h"].values
        tot_d = grp["dose_tot_uGy_h"].values
        # Per-sample step weight dt_w (hours)
        tg = grp["t_hours"].values
        dt_w = np.empty_like(tg)
        dt_w[1:-1] = 0.5 * (tg[2:] - tg[:-2])
        dt_w[0] = tg[1] - tg[0]
        dt_w[-1] = tg[-1] - tg[-2]

        best_8h_saa_frac, best_8h_core_frac, best_8h_tot_frac, best_window_start_utc = -1.0, -1.0, 0.0, 0.0
        best_core_start_utc = 0.0
        tol = 1e-12
        for h0 in np.linspace(0, 23.5, 48):
            in_win = ((hrs_utc - h0) % 24.0) <= 8.0 + 1e-9
            f_saa = float(np.sum((saa_d * dt_w)[in_win]) / max(np.sum(saa_d * dt_w), 1e-12))
            f_core = float(np.sum((saa_c * dt_w)[in_win]) / max(np.sum(saa_c * dt_w), 1e-12))
            if f_saa > best_8h_saa_frac + tol:
                best_8h_saa_frac = f_saa
                best_8h_tot_frac = float(np.sum((tot_d * dt_w)[in_win]) / max(np.sum(tot_d * dt_w), 1e-12))
                best_window_start_utc = float(h0)
            if f_core > best_8h_core_frac + tol:
                best_8h_core_frac = f_core
                best_core_start_utc = float(h0)
        angles = 2.0 * math.pi * hrs_utc / 24.0
        mean_angle = math.atan2(float(np.sum(saa_d * dt_w * np.sin(angles))), float(np.sum(saa_d * dt_w * np.cos(angles))))
        mean_hr_utc = (mean_angle / (2.0 * math.pi) * 24.0) % 24.0
        mean_angle_core = math.atan2(float(np.sum(saa_c * dt_w * np.sin(angles))), float(np.sum(saa_c * dt_w * np.cos(angles))))
        mean_hr_core_utc = (mean_angle_core / (2.0 * math.pi) * 24.0) % 24.0
        daily_rows.append({
            "day_idx": int(d_idx),
            "n_saa_passes_fringe": int(n_passes),
            "n_saa_passes_core": int(n_passes_core),
            "daily_total_dose_uGy": round(float(np.sum(tot_d * dt_w)), 2),
            "daily_saa_dose_uGy": round(float(np.sum(saa_d * dt_w)), 2),
            "saa_share_of_total_pct": round(100.0 * float(np.sum(saa_d * dt_w) / np.sum(tot_d * dt_w)), 2),
            "max_8h_window_saa_fringe_pct": round(100.0 * best_8h_saa_frac, 2),
            "max_8h_window_saa_core_pct": round(100.0 * best_8h_core_frac, 2),
            "max_8h_window_total_pct": round(100.0 * best_8h_tot_frac, 2),
            "saa_window_start_utc_h": round(best_window_start_utc, 2),
            "saa_core_window_start_utc_h": round(best_core_start_utc, 2),
            "saa_centroid_utc_h": round(mean_hr_utc, 3),
            "saa_core_centroid_utc_h": round(mean_hr_core_utc, 3),
        })
    df_daily = pd.DataFrame(daily_rows)

    # Spectral analysis of Stormer cutoff rigidity Rc(t) on uniform 4-min resampled grid
    dt_min = float(np.median(np.diff(t_hours)) * 60.0)
    t_unif_min = np.arange(0.0, t_hours[-1] * 60.0, dt_min)
    rc_unif = np.interp(t_unif_min, t_hours * 60.0, Rc_GV)
    rc_detr = rc_unif - np.mean(rc_unif)
    freqs_cpm = np.fft.rfftfreq(len(rc_detr), d=dt_min)
    psd_rc = np.abs(np.fft.rfft(rc_detr)) ** 2
    valid_mask = (freqs_cpm > 1.0 / 200.0) & (freqs_cpm < 1.0 / 20.0)
    top_idx = np.argmax(psd_rc[valid_mask])
    dom_freq = freqs_cpm[valid_mask][top_idx]
    dom_period_min = 1.0 / dom_freq

    idx_half = np.argmin(np.abs(freqs_cpm - 1.0 / 46.4))
    idx_full = np.argmin(np.abs(freqs_cpm - 1.0 / 92.8))
    ratio_half_to_full = float(psd_rc[idx_half] / max(psd_rc[idx_full], 1e-12))

    df_eph[df_eph["t_hours"] <= 72.0].to_csv(OUT_DATA / "m2_iss_oem_72h_track.csv", index=False)
    df_daily.to_csv(OUT_DATA / "m2_iss_daily_saa_clusters.csv", index=False)
    pd.DataFrame({
        "period_min": np.where(freqs_cpm > 0, 1.0 / np.where(freqs_cpm > 0, freqs_cpm, 1.0), np.nan),
        "freq_cpm": freqs_cpm,
        "psd_Rc": psd_rc,
    }).dropna().query("period_min >= 20 and period_min <= 240").to_csv(OUT_DATA / "m2_stormer_rc_spectrum.csv", index=False)

    rel_summary = {
        "oem_epoch_utc": t0.isoformat() + "Z",
        "oem_epoch_utc_hour": round(epoch_utc_h, 4),
        "n_oem_points": len(df_eph),
        "span_days": round(float(t_hours[-1] / 24.0), 2),
        "mean_alt_km": round(float(np.trapezoid(alt_km, t_hours) / span_h), 2),
        "mean_v_kms": round(float(np.trapezoid(v_norm_kms, t_hours) / span_h), 4),
        "B_ecc_min_uT": round(B_min, 2),
        "dominant_Rc_period_min": round(float(dom_period_min), 2),
        "Rc_PSD_ratio_46min_vs_93min": round(ratio_half_to_full, 2),
        "mean_daily_saa_passes_fringe_22p5uT": round(float(df_daily["n_saa_passes_fringe"].mean()), 2),
        "mean_daily_saa_passes_core_20p6uT": round(float(df_daily["n_saa_passes_core"].mean()), 2),
        "mean_8h_saa_fringe_pct": round(float(df_daily["max_8h_window_saa_fringe_pct"].mean()), 2),
        "mean_8h_saa_core_pct": round(float(df_daily["max_8h_window_saa_core_pct"].mean()), 2),
        "peak_saa_fringe_uGy_h": round(float(np.max(dose_saa_uGy_h)), 1),
        "peak_saa_core_uGy_h": round(float(np.max(dose_saa_core_uGy_h)), 1),
        "SR_drift_us_per_day": round(sr_us_day, 3),
        "GR_drift_us_per_day": round(gr_us_day, 3),
        "Net_proper_time_us_per_day": round(net_us_day, 3),
        "Net_340d_ms": round(net_us_day * 340.0 / 1000.0, 3),
    }
    return df_eph, df_daily, rel_summary


def section_3_circadian_ddr_gating_ode(df_eph, epoch_utc_h):
    """
    Coupled circadian DNA repair gating ODE forced by live ISS SAA dose-rate time series
    under both outer-fringe (B<=22.5 uT) and shielded-hull core (B<=20.6 uT) envelopes.
    Integrates using exact per-step dt_i = t_h[i+1] - t_h[i] and true UTC time
    t_utc = epoch_utc_h + t_h, evaluating BOTH:
      - Primary entrained period tau_circ = 24.0 h (ISS 24-h operational schedule)
      - Free-running sensitivity tau_circ = 24.2 h (human intrinsic circadian period)
    """
    sub = df_eph[df_eph["t_hours"] <= 240.0].copy()
    t_h = sub["t_hours"].values
    t_utc_arr = epoch_utc_h + t_h
    alpha_dsb = 3.5e-5
    k0 = 0.35
    phases = np.linspace(0.0, 23.0, 24)

    rows = []
    for tau_circ in [24.0, 24.2]:
        for regime_name, col_name in [("Outer_SAA_fringe_22p5uT", "dose_tot_uGy_h"), ("Shielded_SAA_core_20p6uT", "dose_tot_core_uGy_h")]:
            d_rate = sub[col_name].values
            for A_circ in [0.25, 0.40, 0.50]:
                for phi in phases:
                    B = 0.0
                    int_B = 0.0
                    int_B2 = 0.0
                    n_sub = 4
                    for i in range(len(t_h) - 1):
                        dt_seg = t_h[i + 1] - t_h[i]
                        if dt_seg <= 0.0:
                            continue
                        h_step = dt_seg / n_sub
                        dr = 0.5 * (d_rate[i] + d_rate[i + 1])
                        t_curr = t_utc_arr[i]
                        for _ in range(n_sub):
                            t_mid = t_curr + 0.5 * h_step
                            k_t = k0 * (1.0 + A_circ * math.cos(2.0 * math.pi * (t_mid - phi) / tau_circ))
                            S = alpha_dsb * dr
                            e_k = math.exp(-k_t * h_step)
                            B_next = B * e_k + (S / k_t) * (1.0 - e_k)
                            B_mid = 0.5 * (B + B_next)
                            int_B += B_mid * h_step
                            int_B2 += (B_mid ** 2) * h_step
                            B = B_next
                            t_curr += h_step
                    rows.append({
                        "tau_circ_h": tau_circ,
                        "saa_regime": regime_name,
                        "A_circ": A_circ,
                        "circadian_peak_phase_utc_h": phi,
                        "integrated_unresolved_DSB_h": int_B,
                        "integrated_quadratic_misrepair_B2_h": int_B2,
                    })

    df_circ = pd.DataFrame(rows)
    summary = []
    for (tau_circ, regime_name, A_circ), grp in df_circ.groupby(["tau_circ_h", "saa_regime", "A_circ"]):
        b_min, b_max = grp["integrated_unresolved_DSB_h"].min(), grp["integrated_unresolved_DSB_h"].max()
        m_min, m_max = grp["integrated_quadratic_misrepair_B2_h"].min(), grp["integrated_quadratic_misrepair_B2_h"].max()
        peak_dsb_phi = grp.loc[grp["integrated_unresolved_DSB_h"].idxmax(), "circadian_peak_phase_utc_h"]
        min_dsb_phi = grp.loc[grp["integrated_unresolved_DSB_h"].idxmin(), "circadian_peak_phase_utc_h"]
        peak_b2_phi = grp.loc[grp["integrated_quadratic_misrepair_B2_h"].idxmax(), "circadian_peak_phase_utc_h"]
        min_b2_phi = grp.loc[grp["integrated_quadratic_misrepair_B2_h"].idxmin(), "circadian_peak_phase_utc_h"]
        summary.append({
            "tau_circ_h": float(tau_circ),
            "saa_regime": regime_name,
            "A_circ": A_circ,
            "DSB_peak_to_trough_ratio": round(b_max / b_min, 4),
            "DSB_peak_to_trough_pct": round(100.0 * (b_max - b_min) / b_min, 2),
            "Misrepair_B2_peak_to_trough_ratio": round(m_max / m_min, 4),
            "Misrepair_B2_peak_to_trough_pct": round(100.0 * (m_max - m_min) / m_min, 2),
            "worst_DSB_I1_phase_utc_h": float(peak_dsb_phi),
            "best_DSB_I1_phase_utc_h": float(min_dsb_phi),
            "worst_B2_I2_phase_utc_h": float(peak_b2_phi),
            "best_B2_I2_phase_utc_h": float(min_b2_phi),
            "passes_F2_DSB_5pct": (100.0 * (b_max - b_min) / b_min) >= 5.0,
            "passes_F2_Misrepair_5pct": (100.0 * (m_max - m_min) / m_min) >= 5.0,
        })
    df_circ.to_csv(OUT_DATA / "m2_circadian_ddr_gating_ode.csv", index=False)
    df_csum = pd.DataFrame(summary)
    df_csum.to_csv(OUT_DATA / "m2_circadian_ddr_gating_summary.csv", index=False)
    return df_csum


def ar1_red_noise_bartels_pvalue(x_detr, freqs_d, bartels_mask, n_surr=1000):
    """
    Test normalized Bartels-band (24-31 d) peak power against N=1,000 lag-1 AR(1) red-noise
    surrogates matching the empirical lag-1 autocorrelation and variance of x_detr.
    """
    x_std = (x_detr - np.mean(x_detr)) / max(np.std(x_detr), 1e-12)
    rho1 = float(np.corrcoef(x_std[:-1], x_std[1:])[0, 1])
    rho1 = max(min(rho1, 0.995), -0.995)
    psd_obs = np.abs(np.fft.rfft(x_std)) ** 2
    obs_peak_frac = float(np.max(psd_obs[bartels_mask]) / np.sum(psd_obs[1:]))

    n_len = len(x_std)
    sigma_e = math.sqrt(1.0 - rho1 ** 2)
    exceed = 0
    for _ in range(n_surr):
        eps = RNG.normal(0.0, sigma_e, size=n_len)
        sim = np.empty(n_len)
        sim[0] = RNG.normal(0.0, 1.0)
        for t in range(1, n_len):
            sim[t] = rho1 * sim[t - 1] + eps[t]
        sim_detr = signal.detrend(sim)
        psd_sim = np.abs(np.fft.rfft(sim_detr)) ** 2
        sim_peak_frac = float(np.max(psd_sim[bartels_mask]) / np.sum(psd_sim[1:]))
        if sim_peak_frac >= obs_peak_frac:
            exceed += 1
    p_ar1 = (1.0 + exceed) / (n_surr + 1.0)
    return rho1, obs_peak_frac, p_ar1


def section_4_solar_wind_parker_modulation():
    """Analyze live NOAA SWPC (11-yr cycle) and NASA SPDF OMNI2 (2021-2024 27-d rotation)."""
    with open(RAW_DIR / "noaa_solar_cycle.json") as f:
        noaa = json.load(f)
    df_noaa = pd.DataFrame(noaa)
    df_noaa["ssn"] = pd.to_numeric(df_noaa["ssn"], errors="coerce")
    df_noaa["f10.7"] = pd.to_numeric(df_noaa["f10.7"], errors="coerce")
    df_noaa = df_noaa.dropna(subset=["ssn"]).reset_index(drop=True)
    ssn_arr = df_noaa["ssn"].values[-720:]
    ssn_detr = ssn_arr - np.mean(ssn_arr)
    freqs_m = np.fft.rfftfreq(len(ssn_detr), d=1.0)
    psd_ssn = np.abs(np.fft.rfft(ssn_detr)) ** 2
    mask_11 = (freqs_m > 1.0 / 240.0) & (freqs_m < 1.0 / 48.0)
    dom_11_yr = (1.0 / freqs_m[mask_11][np.argmax(psd_ssn[mask_11])]) / 12.0

    omni_rows = []
    for yr in [2021, 2022, 2023, 2024]:
        p = RAW_DIR / f"omni2_{yr}.dat"
        with open(p) as f:
            for line in f:
                parts = line.split()
                if len(parts) < 51:
                    continue
                y_i, doy_i, hr_i = int(parts[0]), int(parts[1]), int(parts[2])
                b_mag = float(parts[9])
                v_sw = float(parts[24])
                r_ssn = float(parts[39])
                f107 = float(parts[50])
                omni_rows.append((
                    y_i, doy_i, hr_i,
                    np.nan if b_mag >= 999.0 else b_mag,
                    np.nan if v_sw >= 9990.0 else v_sw,
                    np.nan if r_ssn >= 999.0 else r_ssn,
                    np.nan if f107 >= 999.0 else f107,
                ))
    df_omni = pd.DataFrame(omni_rows, columns=["year", "doy", "hour", "imf_B_nT", "v_sw_kms", "ssn", "f107"])
    df_day = df_omni.groupby(["year", "doy"], as_index=False).mean()
    df_day["v_sw_kms"] = df_day["v_sw_kms"].interpolate(limit_direction="both")
    df_day["imf_B_nT"] = df_day["imf_B_nT"].interpolate(limit_direction="both")
    df_day["f107"] = df_day["f107"].interpolate(limit_direction="both")
    df_day["parker_VB_proxy"] = df_day["v_sw_kms"] * df_day["imf_B_nT"]

    v_detr = signal.detrend(df_day["v_sw_kms"].values)
    vb_detr = signal.detrend(df_day["parker_VB_proxy"].values)
    freqs_d = np.fft.rfftfreq(len(v_detr), d=1.0)
    psd_v = np.abs(np.fft.rfft(v_detr)) ** 2
    psd_vb = np.abs(np.fft.rfft(vb_detr)) ** 2

    bartels_mask = (freqs_d >= 1.0 / 31.0) & (freqs_d <= 1.0 / 24.0)
    peak_period_v_d = 1.0 / freqs_d[bartels_mask][np.argmax(psd_v[bartels_mask])]
    peak_period_vb_d = 1.0 / freqs_d[bartels_mask][np.argmax(psd_vb[bartels_mask])]

    # Explicit AR(1) red-noise spectral significance test for the Bartels peak (separate from V_sw vs B_IMF correlation!)
    rho1_v, frac_v_bartels, p_ar1_v_bartels = ar1_red_noise_bartels_pvalue(v_detr, freqs_d, bartels_mask, n_surr=1000)
    rho1_vb, frac_vb_bartels, p_ar1_vb_bartels = ar1_red_noise_bartels_pvalue(vb_detr, freqs_d, bartels_mask, n_surr=1000)

    # Cross-correlation between detrended V_sw and IMF B gated by N=1,000 Fourier surrogates & circular shifts
    y_b = signal.detrend(df_day["imf_B_nT"].values)
    obs_r_vb, obs_p_vb = stats.pearsonr(v_detr, y_b)

    fft_x = np.fft.rfft(v_detr)
    amps_x = np.abs(fft_x)
    n_surr = 1000
    r_fourier = np.empty(n_surr)
    r_circ = np.empty(n_surr)
    n_len = len(v_detr)
    for k in range(n_surr):
        phases = RNG.uniform(0.0, 2.0 * np.pi, size=len(fft_x))
        phases[0] = 0.0
        if n_len % 2 == 0:
            phases[-1] = 0.0
        surr_x = np.fft.irfft(amps_x * np.exp(1j * phases), n=n_len)
        r_fourier[k] = np.corrcoef(surr_x, y_b)[0, 1]
        shift = int(RNG.integers(1, n_len))
        r_circ[k] = np.corrcoef(np.roll(v_detr, shift), y_b)[0, 1]

    p_fourier_vb = (1.0 + np.sum(np.abs(r_fourier) >= abs(obs_r_vb))) / (n_surr + 1.0)
    p_circ_vb = (1.0 + np.sum(np.abs(r_circ) >= abs(obs_r_vb))) / (n_surr + 1.0)

    df_day.to_csv(OUT_DATA / "m2_omni2_daily_2021_2024.csv", index=False)
    pd.DataFrame({
        "period_days": np.where(freqs_d > 0, 1.0 / freqs_d, np.nan),
        "freq_cpd": freqs_d,
        "psd_v_sw": psd_v,
        "psd_parker_VB": psd_vb,
    }).dropna().query("period_days >= 5 and period_days <= 120").to_csv(OUT_DATA / "m2_omni2_bartels_spectrum.csv", index=False)

    sw_summary = {
        "noaa_months_analyzed": len(ssn_arr),
        "noaa_dominant_solar_cycle_years": round(float(dom_11_yr), 2),
        "omni2_days_2021_2024": len(df_day),
        "omni2_mean_Vsw_kms": round(float(df_day["v_sw_kms"].mean()), 1),
        "omni2_mean_IMFB_nT": round(float(df_day["imf_B_nT"].mean()), 2),
        "bartels_peak_Vsw_days": round(float(peak_period_v_d), 2),
        "bartels_peak_ParkerVB_days": round(float(peak_period_vb_d), 2),
        "bartels_Vsw_AR1_rho1": round(rho1_v, 4),
        "bartels_Vsw_AR1_spectral_p_1000": round(float(p_ar1_v_bartels), 4),
        "bartels_ParkerVB_AR1_rho1": round(rho1_vb, 4),
        "bartels_ParkerVB_AR1_spectral_p_1000": round(float(p_ar1_vb_bartels), 4),
        "detrended_Vsw_vs_IMFB_r": round(float(obs_r_vb), 4),
        "detrended_Vsw_vs_IMFB_p_param": float(obs_p_vb),
        "detrended_Vsw_vs_IMFB_p_Fourier_1000": round(float(p_fourier_vb), 4),
        "detrended_Vsw_vs_IMFB_p_CircShift_1000": round(float(p_circ_vb), 4),
    }
    return sw_summary


if __name__ == "__main__":
    print("=== MODULE 2: LEO ASTRODYNAMICS, MICRODOSIMETRY & CIRCADIAN GATING ===")
    p_sum, _ = section_1_poisson_microdosimetry()
    print("Section 1 (Poisson Microdosimetry):", json.dumps(p_sum, indent=2))

    df_eph, df_daily, rel_sum = j2000_to_geodetic_and_saa(RAW_DIR / "iss_oem_j2k.txt")
    print("\nSection 2 (Live NASA ISS J2000 OEM Ephemeris, SAA Clusters & Proper Time):")
    print(json.dumps(rel_sum, indent=2))
    print(df_daily.head(8).to_string(index=False))

    df_csum = section_3_circadian_ddr_gating_ode(df_eph, rel_sum["oem_epoch_utc_hour"])
    print("\nSection 3 (Coupled SAA x Circadian DDR Gating ODE — 24.0 h Primary & 24.2 h Sensitivity):")
    print(df_csum.to_string(index=False))

    sw_sum = section_4_solar_wind_parker_modulation()
    print("\nSection 4 (Live NOAA SWPC 11-yr & NASA OMNI2 27-d Parker Modulation):")
    print(json.dumps(sw_sum, indent=2))

    with open(OUT_DATA / "m2_summary.json", "w") as f:
        json.dump({"poisson": p_sum, "iss_ephemeris": rel_sum, "solar_wind": sw_sum}, f, indent=2)
