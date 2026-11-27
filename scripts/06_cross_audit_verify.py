#!/usr/bin/env python3
"""
Module 6: Cross-Audit Verification Digest
Reads every curated CSV/JSON table in spaceflight_quantum_somatic_paper/data/
and prints exact, verbatim summary tables for zero-error manuscript insertion.
"""
import json
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


def print_sec(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def main():
    print_sec("MODULE 1: OPEN-QUANTUM BOUNDARY, ANTIOXIDANT BUFFERING & PCPT")
    for fn in [
        "m1_energy_relaxation_hierarchy.csv",
        "m1_sle_mfe_summary.csv",
        "m1_antioxidant_buffering_summary.csv",
        "m1_eckart_pcpt_calibration.csv",
        "m1_pcpt_strain_coupling.csv",
        "m1_pdb_polymerase_audit.csv",
    ]:
        print(f"\n--- {fn} ---")
        df = pd.read_csv(DATA_DIR / fn)
        print(df.to_string(index=False))

    print_sec("MODULE 2: LEO ASTRODYNAMICS, POISSON MICRODOSIMETRY, CIRCADIAN & PARKER")
    with open(DATA_DIR / "m2_summary.json") as f:
        print(json.dumps(json.load(f), indent=2))
    for fn in ["m2_poisson_microdosimetry.csv", "m2_circadian_ddr_gating_summary.csv"]:
        print(f"\n--- {fn} ---")
        print(pd.read_csv(DATA_DIR / fn).to_string(index=False))

    print_sec("MODULE 3: SOMATIC BIFURCATION & PUBLIC MULTI-OMICS AUDITS")
    with open(DATA_DIR / "m3_summary.json") as f:
        print(json.dumps(json.load(f), indent=2))
    for fn in [
        "m3_somatic_moran_lthsc.csv",
        "m3_osd569_cbc_timepoint_summary.csv",
        "m3_gse276490_axiom1_mmej_cnhej.csv",
        "m3_osd530_jaxa_cfrna_ddr.csv",
        "m3_rodent_deseq2_summary.csv",
    ]:
        print(f"\n--- {fn} ---")
        print(pd.read_csv(DATA_DIR / fn).to_string(index=False))
    print("\n--- m3_rodent_deseq2_targets.csv (focus genes) ---")
    df_d = pd.read_csv(DATA_DIR / "m3_rodent_deseq2_targets.csv")
    focus = ["Per2", "Cry2", "Cry1", "Clock", "Bmal1", "Fkbp5", "Tsc22d3", "Tet1", "Dnmt3a", "Xrcc5", "Xrcc6", "Prkdc", "Parp1", "Polq", "Lig3", "Trp53", "Ppm1d", "Atm", "Chek1", "Xpa"]
    print(df_d[df_d["symbol"].isin(focus)][["study", "symbol", "baseMean", "log2FoldChange", "pvalue", "padj"]].to_string(index=False))

    print_sec("MODULE 4: MIYAKE COLLAPSE, UNIFIED PHASE DIAGRAM & WET-LAB POWER")
    for fn in [
        "m4_miyake_coalescent_collapse.csv",
        "m4_unified_phase_diagram.csv",
        "m4_wetlab_cd34_cfu_power.csv",
        "m4_wetlab_duplex_power.csv",
    ]:
        print(f"\n--- {fn} ---")
        print(pd.read_csv(DATA_DIR / fn).to_string(index=False))


if __name__ == "__main__":
    main()
