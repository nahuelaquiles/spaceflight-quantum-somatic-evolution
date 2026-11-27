#!/usr/bin/env python3
"""
Stage 0: Deterministic fetcher for all verified open-access NASA OSDR,
NCBI GEO, RCSB PDB, NOAA SWPC, NASA SPDF OMNI2, and NASA ISS ephemeris datasets.

All files are written into ./raw_data (or $SPACEFLIGHT_RAW_DIR if set), with
RCSB PDB mmCIF files placed in ./raw_data/pdb_structures (or $SPACEFLIGHT_PDB_DIR).
"""
import json
import os
import socket
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

socket.setdefaulttimeout(60)

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = Path(os.environ.get("SPACEFLIGHT_RAW_DIR", str(REPO_ROOT / "raw_data")))
PDB_DIR = Path(os.environ.get("SPACEFLIGHT_PDB_DIR", str(RAW_DIR / "pdb_structures")))
RAW_DIR.mkdir(parents=True, exist_ok=True)
PDB_DIR.mkdir(parents=True, exist_ok=True)

OSDR_BASE = "https://osdr.nasa.gov/geode-py/ws/studies"

# Tuple: (relative_filename, url, source, dest_dir, required_flag)
DOWNLOADS = [
    # OSD-569: Inspiration4 Whole Blood (CBC + ISA)
    ("OSD-569_CBC_transformed.csv", f"{OSDR_BASE}/OSD-569/download?source=datamanager&file=LSDS-7_Complete_Blood_Count_CBC_TRANSFORMED.csv", "OSD-569", RAW_DIR, True),
    ("OSD-569_CBC_submitted.csv", f"{OSDR_BASE}/OSD-569/download?source=datamanager&file=LSDS-7_Complete_Blood_Count_CBC.upload_SUBMITTED.csv", "OSD-569", RAW_DIR, False),
    ("OSD-569_ISA.zip", f"{OSDR_BASE}/OSD-569/download?source=datamanager&file=OSD-569_metadata_OSD-569-ISA.zip", "OSD-569", RAW_DIR, False),
    # OSD-570: Inspiration4 PBMC snRNA-seq processed
    ("OSD-570_snRNAseq.xlsx", f"{OSDR_BASE}/OSD-570/download?source=datamanager&file=GLDS-562_snRNA-Seq_PBMC_Gene_Expression_snRNA-seq_Processed_Data.xlsx", "OSD-570", RAW_DIR, True),
    ("OSD-570_ISA.zip", f"{OSDR_BASE}/OSD-570/download?source=datamanager&file=OSD-570_metadata_OSD-570-ISA.zip", "OSD-570", RAW_DIR, False),
    # OSD-571: Inspiration4 Plasma Metabolomics & Proteomics
    ("OSD-571_metabolomics.xlsx", f"{OSDR_BASE}/OSD-571/download?source=datamanager&file=GLDS-563_metabolomics_Plasma_Metabolomics_Processed_Data.xlsx", "OSD-571", RAW_DIR, True),
    ("OSD-571_proteomics.xlsx", f"{OSDR_BASE}/OSD-571/download?source=datamanager&file=GLDS-563_proteomics_Plasma_Proteomics_Processed_Data.xlsx", "OSD-571", RAW_DIR, True),
    ("OSD-571_ISA.zip", f"{OSDR_BASE}/OSD-571/download?source=datamanager&file=OSD-571_metadata_OSD-571-ISA.zip", "OSD-571", RAW_DIR, False),
    # OSD-530: JAXA CFE Plasma cfRNA (6 astronauts, 64 samples)
    ("OSD-530_totalcount_3group.xlsx", f"{OSDR_BASE}/OSD-530/download?source=datamanager&file=GLDS-530_rna-seq_TGB_050_64samples_3group_totalcount.xlsx", "OSD-530", RAW_DIR, True),
    ("OSD-530_scalingnorm_3group.xlsx", f"{OSDR_BASE}/OSD-530/download?source=datamanager&file=GLDS-530_rna-seq_TGB_050_64samples_3group_totalcount_all0removed_scalingnormalized.xlsx", "OSD-530", RAW_DIR, False),
    ("OSD-530_ISA.zip", f"{OSDR_BASE}/OSD-530/download?source=datamanager&file=OSD-530_metadata_OSD-530-ISA.zip", "OSD-530", RAW_DIR, False),
    # OSD-104: RR-1 Mouse Soleus raw counts
    ("OSD-104_STAR_counts.csv", f"{OSDR_BASE}/OSD-104/download?source=datamanager&file=GLDS-104_rna_seq_STAR_Unnormalized_Counts_GLbulkRNAseq.csv", "OSD-104", RAW_DIR, True),
    ("OSD-104_RSEM_counts.csv", f"{OSDR_BASE}/OSD-104/download?source=datamanager&file=GLDS-104_rna_seq_RSEM_Unnormalized_Counts_GLbulkRNAseq.csv", "OSD-104", RAW_DIR, False),
    ("OSD-104_SampleTable.csv", f"{OSDR_BASE}/OSD-104/download?source=datamanager&file=GLDS-104_rna_seq_SampleTable_GLbulkRNAseq.csv", "OSD-104", RAW_DIR, True),
    ("OSD-104_ISA.zip", f"{OSDR_BASE}/OSD-104/download?source=datamanager&file=OSD-104_metadata_OSD-104-ISA.zip", "OSD-104", RAW_DIR, False),
    # OSD-105: RR-1 Mouse Tibialis Anterior raw counts + WGBS tiles
    ("OSD-105_STAR_counts.csv", f"{OSDR_BASE}/OSD-105/download?source=datamanager&file=GLDS-105_rna_seq_STAR_Unnormalized_Counts_GLbulkRNAseq.csv", "OSD-105", RAW_DIR, True),
    ("OSD-105_RSEM_counts.csv", f"{OSDR_BASE}/OSD-105/download?source=datamanager&file=GLDS-105_rna_seq_RSEM_Unnormalized_Counts_GLbulkRNAseq.csv", "OSD-105", RAW_DIR, False),
    ("OSD-105_SampleTable.csv", f"{OSDR_BASE}/OSD-105/download?source=datamanager&file=GLDS-105_rna_seq_SampleTable_GLbulkRNAseq.csv", "OSD-105", RAW_DIR, True),
    ("OSD-105_WGBS_tiles.csv", f"{OSDR_BASE}/OSD-105/download?source=datamanager&file=GLDS-105_Gwgbs_differential_methylation_tiles_GLMethylSeq.csv", "OSD-105", RAW_DIR, True),
    ("OSD-105_ISA.zip", f"{OSDR_BASE}/OSD-105/download?source=datamanager&file=OSD-105_metadata_OSD-105-ISA.zip", "OSD-105", RAW_DIR, False),
    # OSD-140 / GLDS-140: Mars-520d Ground Isolation (metadata + processed parts 1 & 2)
    ("OSD-140_ISA.zip", f"{OSDR_BASE}/OSD-140/download?source=datamanager&file=OSD-140_metadata_E-GEOD-64950-ISA.zip", "OSD-140", RAW_DIR, True),
    ("OSD-140_processed2.zip", f"{OSDR_BASE}/OSD-140/download?source=datamanager&file=GLDS-140_epigenomics_E-GEOD-64950.processed.2.zip", "OSD-140", RAW_DIR, True),
    ("OSD-140_E-GEOD-64950_processed1.zip", f"{OSDR_BASE}/OSD-140/download?source=datamanager&file=GLDS-140_epigenomics_E-GEOD-64950.processed.1.zip", "OSD-140", RAW_DIR, True),
    # Axiom-1 cohorts (NCBI GEO GSE276323 methylation, GSE276490 RNA-seq TPM; optional OSDR ISA mirrors)
    ("OSD-903_ISA.zip", f"{OSDR_BASE}/OSD-903/download?source=datamanager&file=OSD-903_metadata_OSD-903-ISA.zip", "OSD-903", RAW_DIR, False),
    ("OSD-943_ISA.zip", f"{OSDR_BASE}/OSD-943/download?source=datamanager&file=OSD-943_metadata_OSD-943-ISA.zip", "OSD-943", RAW_DIR, False),
    ("GSE276323_Normalized_space_DNA_methylation.csv.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE276nnn/GSE276323/suppl/GSE276323_Normalized_space_DNA_methylation.csv.gz", "NCBI_GEO", RAW_DIR, True),
    ("GSE276490/GSE276490_tpM_R.tsv.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE276nnn/GSE276490/suppl/GSE276490_tpM_R.tsv.gz", "NCBI_GEO", RAW_DIR, True),
    # RCSB PDB Polymerase Structures (mmCIF)
    ("6TNY.cif", "https://files.rcsb.org/download/6TNY.cif", "RCSB_PDB", PDB_DIR, True),
    ("3NCI.cif", "https://files.rcsb.org/download/3NCI.cif", "RCSB_PDB", PDB_DIR, True),
    ("3IAY.cif", "https://files.rcsb.org/download/3IAY.cif", "RCSB_PDB", PDB_DIR, True),
    ("1LV5.cif", "https://files.rcsb.org/download/1LV5.cif", "RCSB_PDB", PDB_DIR, True),
    ("2HQA.cif", "https://files.rcsb.org/download/2HQA.cif", "RCSB_PDB", PDB_DIR, True),
    # Space weather & NASA ISS Ephemeris
    ("noaa_solar_cycle.json", "https://services.swpc.noaa.gov/json/solar-cycle/observed-solar-cycle-indices.json", "NOAA_SWPC", RAW_DIR, True),
    ("omni2_2021.dat", "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_2021.dat", "NASA_OMNI2", RAW_DIR, True),
    ("omni2_2022.dat", "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_2022.dat", "NASA_OMNI2", RAW_DIR, True),
    ("omni2_2023.dat", "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_2023.dat", "NASA_OMNI2", RAW_DIR, True),
    ("omni2_2024.dat", "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_2024.dat", "NASA_OMNI2", RAW_DIR, True),
    ("iss_tle_celestrak.txt", "https://celestrak.org/NORAD/elements/gp.php?CATNR=25544&FORMAT=TLE", "CelesTrak", RAW_DIR, False),
    ("iss_oem_j2k.txt", "https://nasa-public-data.s3.amazonaws.com/iss-coords/current/ISS_OEM/ISS.OEM_J2K_EPH.txt", "NASA_ISS_OEM", RAW_DIR, True),
]

session = requests.Session()
session.headers.update({"User-Agent": "SpaceflightQuantumSomaticPipeline/2.0"})


def fetch_one(item):
    fname, url, source, dest_dir, required = item
    dest = dest_dir / fname
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return {"file": fname, "source": source, "required": required, "status": "cached", "bytes": dest.stat().st_size, "url": url}
    for attempt in range(3):
        try:
            r = session.get(url, timeout=90, stream=True)
            if r.status_code == 200:
                tmp = dest.with_suffix(dest.suffix + ".tmp")
                nbytes = 0
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=131072):
                        if chunk:
                            f.write(chunk)
                            nbytes += len(chunk)
                tmp.rename(dest)
                return {"file": fname, "source": source, "required": required, "status": "200", "bytes": nbytes, "url": url}
            elif r.status_code in (429, 502, 503, 504):
                time.sleep(2 ** attempt)
            else:
                return {"file": fname, "source": source, "required": required, "status": f"HTTP_{r.status_code}", "bytes": 0, "url": url}
        except Exception as e:
            if attempt == 2:
                return {"file": fname, "source": source, "required": required, "status": f"ERR:{type(e).__name__}", "bytes": 0, "url": url}
            time.sleep(2 ** attempt)
    return {"file": fname, "source": source, "required": required, "status": "FAILED", "bytes": 0, "url": url}


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(fetch_one, DOWNLOADS))
    ok = sum(1 for r in results if r["status"] in ("200", "cached"))
    print(f"Downloaded/cached {ok}/{len(results)} files into {RAW_DIR}")
    for r in results:
        req_tag = "REQ" if r["required"] else "OPT"
        print(f"  [{r['status']:>8}] [{req_tag}] {r['file']:<48} {r['bytes']/1e6:7.2f} MB  ({r['source']})")

    # Backwards-compatible extraction if user placed GSE276490_RAW.tar manually
    gse_tar = RAW_DIR / "GSE276490_RAW.tar"
    gse_dir = RAW_DIR / "GSE276490"
    if gse_tar.exists() and not any(gse_dir.glob("*.tsv.gz")):
        gse_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(gse_tar, "r") as tf:
            tf.extractall(gse_dir)
        print(f"Extracted {gse_tar.name} into {gse_dir}")

    with open(RAW_DIR / "fetch_manifest.json", "w") as f:
        json.dump(results, f, indent=2)

    req_failures = [r for r in results if r["required"] and r["status"] not in ("200", "cached")]
    if req_failures:
        names = ", ".join(r["file"] for r in req_failures)
        raise SystemExit(f"Download incomplete: {len(req_failures)} required files failed ({names}); inspect fetch_manifest.json")
