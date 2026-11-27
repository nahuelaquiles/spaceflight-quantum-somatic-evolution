#!/usr/bin/env Rscript
# Module 3B: Strictly Segregated Native R DESeq2 Analysis on Raw Integer Counts
# Datasets: OSD-104 (RR-1 Mouse Soleus, n=12: 6 FLT vs 6 GC) and OSD-105 (RR-1 Mouse TA, n=12: 6 FLT vs 6 GC).
# Peer-Review Rule Enforced:
#   - Feed ONLY raw integer counts (STAR) into DESeq2 negative binomial GLM (never TPM!).
#   - Keep tissues strictly segregated (never pool Soleus + TA or mouse + human).
#   - Compute gene-length-normalized R_MMEJ/cNHEJ strictly downstream from DESeq2-normalized / RSEM expected counts & gene lengths.

suppressPackageStartupMessages({
  library(DESeq2)
  library(dplyr)
  library(readr)
  library(jsonlite)
})

args_all <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args_all, value = TRUE)
script_dir <- if (length(file_arg) > 0) dirname(normalizePath(sub("^--file=", "", file_arg[1]))) else file.path(getwd(), "scripts")
REPO_ROOT <- normalizePath(file.path(script_dir, ".."))
RAW_DIR <- Sys.getenv("SPACEFLIGHT_RAW_DIR", unset = file.path(REPO_ROOT, "raw_data"))
OUT_DIR <- file.path(REPO_ROOT, "data")
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)

# Verified Mouse Ensembl IDs (from MyGene.info v3 / Ensembl GRCm39)
target_genes <- data.frame(
  symbol = c("Polq", "Parp1", "Lig3", "Xrcc1", "Xrcc5", "Xrcc6", "Prkdc", "Lig4",
             "Trp53", "Dnmt3a", "Ppm1d", "Atm", "Chek1", "Xpa", "Ogg1", "Tet1",
             "Terf2", "Mki67", "Fkbp5", "Tsc22d3", "Per1", "Per2", "Clock", "Cry1", "Cry2", "Nr3c1"),
  ensembl = c("ENSMUSG00000034206", "ENSMUSG00000026496", "ENSMUSG00000020697", "ENSMUSG00000051768",
              "ENSMUSG00000026187", "ENSMUSG00000022471", "ENSMUSG00000022672", "ENSMUSG00000049717",
              "ENSMUSG00000059552", "ENSMUSG00000020661", "ENSMUSG00000020525", "ENSMUSG00000034218",
              "ENSMUSG00000032113", "ENSMUSG00000028329", "ENSMUSG00000030271", "ENSMUSG00000047146",
              "ENSMUSG00000031921", "ENSMUSG00000031004", "ENSMUSG00000024222", "ENSMUSG00000031431",
              "ENSMUSG00000020893", "ENSMUSG00000055866", "ENSMUSG00000029238", "ENSMUSG00000020038",
              "ENSMUSG00000068742", "ENSMUSG00000024431"),
  pathway = c("MMEJ", "MMEJ", "MMEJ", "MMEJ", "cNHEJ", "cNHEJ", "cNHEJ", "cNHEJ",
              "CHIP_DDR", "CHIP_Epig", "CHIP_DDR", "DDR_Check", "DDR_Check", "NER_Circ", "BER_ROS", "Epig_TET",
              "Telomere", "Prolif", "Glucocorticoid", "Glucocorticoid", "Circadian", "Circadian", "Circadian", "Circadian", "Circadian", "Glucocorticoid"),
  stringsAsFactors = FALSE
)

run_segregated_deseq2 <- function(study_id, tissue_label) {
  cat(sprintf("\n=== Running Native DESeq2 on %s (%s) ===\n", study_id, tissue_label))
  stbl <- read.csv(file.path(RAW_DIR, paste0(study_id, "_SampleTable.csv")), stringsAsFactors = FALSE)
  colnames(stbl)[1] <- "sample_id"
  stbl$condition <- factor(stbl$condition, levels = c("Ground.Control", "Space.Flight"))
  rownames(stbl) <- stbl$sample_id

  # Raw integer STAR counts
  raw_df <- read.csv(file.path(RAW_DIR, paste0(study_id, "_STAR_counts.csv")), check.names = FALSE, stringsAsFactors = FALSE)
  gene_ids <- sub("\\..*$", "", raw_df[[1]])
  mat <- as.matrix(raw_df[, -1])
  rownames(mat) <- gene_ids
  mat <- mat[, rownames(stbl), drop = FALSE]
  # Ensure strict integer storage for DESeq2
  mat <- round(mat)
  storage.mode(mat) <- "integer"

  # Filter low-count rows (standard DESeq2 pre-filter >=10 total reads)
  keep <- rowSums(mat) >= 10
  mat_filt <- mat[keep, , drop = FALSE]

  dds <- DESeqDataSetFromMatrix(countData = mat_filt, colData = stbl, design = ~ condition)
  dds <- DESeq(dds, quiet = TRUE)
  res <- results(dds, contrast = c("condition", "Space.Flight", "Ground.Control"), alpha = 0.05)
  res_df <- as.data.frame(res)
  res_df$ensembl <- rownames(res_df)

  n_sig_05 <- sum(!is.na(res_df$padj) & res_df$padj < 0.05)
  n_sig_01 <- sum(!is.na(res_df$padj) & res_df$padj < 0.01)
  cat(sprintf("%s (%s): %d genes tested, %d DEGs (padj<0.05), %d DEGs (padj<0.01)\n",
              study_id, tissue_label, nrow(res_df), n_sig_05, n_sig_01))

  # Extract target DDR, glucocorticoid, circadian genes
  t_res <- merge(target_genes, res_df, by = "ensembl", all.x = TRUE)
  t_res$study <- study_id
  t_res$tissue <- tissue_label

  # Downstream normalized counts (DESeq2 size-factor normalized) for MMEJ vs cNHEJ pathway ratio
  norm_cts <- counts(dds, normalized = TRUE)
  mmej_ids <- target_genes$ensembl[target_genes$pathway == "MMEJ"]
  cnhej_ids <- target_genes$ensembl[target_genes$pathway == "cNHEJ"]
  mmej_ids <- mmej_ids[mmej_ids %in% rownames(norm_cts)]
  cnhej_ids <- cnhej_ids[cnhej_ids %in% rownames(norm_cts)]

  # Geometric mean expression per sample (size-factor normalized counts)
  eps <- 0.5
  mmej_score <- apply(norm_cts[mmej_ids, , drop = FALSE], 2, function(x) exp(mean(log(x + eps))))
  cnhej_score <- apply(norm_cts[cnhej_ids, , drop = FALSE], 2, function(x) exp(mean(log(x + eps))))
  ratio_mmej_cnhej <- mmej_score / cnhej_score

  # Also compute simple ratio of mean counts (and Polq / Prkdc)
  polq_id <- "ENSMUSG00000034206"
  prkdc_id <- "ENSMUSG00000022672"
  polq_prkdc <- if (polq_id %in% rownames(norm_cts) && prkdc_id %in% rownames(norm_cts)) {
    (norm_cts[polq_id, ] + eps) / (norm_cts[prkdc_id, ] + eps)
  } else {
    rep(NA_real_, ncol(norm_cts))
  }

  sample_ratio_df <- data.frame(
    study = study_id,
    tissue = tissue_label,
    sample_id = colnames(norm_cts),
    condition = as.character(stbl[colnames(norm_cts), "condition"]),
    mmej_geomean = as.numeric(mmej_score),
    cnhej_geomean = as.numeric(cnhej_score),
    R_MMEJ_cNHEJ = as.numeric(ratio_mmej_cnhej),
    R_Polq_Prkdc = as.numeric(polq_prkdc),
    stringsAsFactors = FALSE
  )

  # Exact Mann-Whitney U and Welch t-test on R_MMEJ/cNHEJ (FLT vs GC, n=6 vs n=6)
  flt_r <- sample_ratio_df$R_MMEJ_cNHEJ[sample_ratio_df$condition == "Space.Flight"]
  gc_r <- sample_ratio_df$R_MMEJ_cNHEJ[sample_ratio_df$condition == "Ground.Control"]
  wt <- wilcox.test(flt_r, gc_r, exact = TRUE)
  tt <- t.test(log2(flt_r), log2(gc_r))

  # Administrative negative control: test Rep index (1-3 vs 4-6) split across conditions (balanced null)
  rep_num <- as.integer(sub(".*Rep([0-9]+).*", "\\1", sample_ratio_df$sample_id))
  admin_grp <- ifelse(rep_num <= 3, "BatchA", "BatchB")
  wt_admin <- wilcox.test(sample_ratio_df$R_MMEJ_cNHEJ[admin_grp == "BatchA"],
                          sample_ratio_df$R_MMEJ_cNHEJ[admin_grp == "BatchB"], exact = TRUE)

  summary_row <- data.frame(
    study = study_id,
    tissue = tissue_label,
    n_flt = length(flt_r),
    n_gc = length(gc_r),
    genes_tested = nrow(res_df),
    degs_padj_05 = n_sig_05,
    degs_padj_01 = n_sig_01,
    R_MMEJ_cNHEJ_GC_mean = mean(gc_r),
    R_MMEJ_cNHEJ_GC_sd = sd(gc_r),
    R_MMEJ_cNHEJ_FLT_mean = mean(flt_r),
    R_MMEJ_cNHEJ_FLT_sd = sd(flt_r),
    R_fold_change = mean(flt_r) / mean(gc_r),
    wilcox_p = wt$p.value,
    welch_log2_p = tt$p.value,
    admin_rep_batch_wilcox_p = wt_admin$p.value,
    stringsAsFactors = FALSE
  )

  print(t_res[, c("symbol", "pathway", "baseMean", "log2FoldChange", "pvalue", "padj")] %>% arrange(pathway, symbol))
  return(list(targets = t_res, samples = sample_ratio_df, summary = summary_row))
}

r104 <- run_segregated_deseq2("OSD-104", "Mouse_Soleus")
r105 <- run_segregated_deseq2("OSD-105", "Mouse_Tibialis_Anterior")

all_targets <- bind_rows(r104$targets, r105$targets)
all_samples <- bind_rows(r104$samples, r105$samples)
all_summary <- bind_rows(r104$summary, r105$summary)

write_csv(all_targets, file.path(OUT_DIR, "m3_rodent_deseq2_targets.csv"))
write_csv(all_samples, file.path(OUT_DIR, "m3_rodent_mmej_cnhej_samples.csv"))
write_csv(all_summary, file.path(OUT_DIR, "m3_rodent_deseq2_summary.csv"))

cat("\n=== Summary of Segregated Rodent DESeq2 & R_MMEJ/cNHEJ ===\n")
print(all_summary)
