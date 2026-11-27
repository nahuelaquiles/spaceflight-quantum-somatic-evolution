#!/usr/bin/env Rscript
# Module 3B: Strictly Segregated Native R DESeq2 Analysis on Raw Integer Counts
# Datasets: OSD-104 (RR-1 Mouse Soleus, n=12: 6 FLT vs 6 GC) and OSD-105 (RR-1 Mouse TA, n=12: 6 FLT vs 6 GC).
# Methodology:
#   - Feed ONLY raw integer counts (STAR) into DESeq2 negative binomial GLM (never TPM).
#   - Keep tissues strictly segregated in primary differential expression tests (never pool Soleus + TA).
#   - Compute exploratory 4-gene MMEJ (Polq, Parp1, Lig3, Xrcc1) vs 4-gene cNHEJ (Xrcc5, Xrcc6, Prkdc, Lig4)
#     geometric-mean transcript ratio from DESeq2 size-factor-normalized counts (gene-length constants cancel
#     in Space Flight / Ground Control fold changes of the geometric-mean ratio).
#   - Perform a formal paired within-animal tissue-by-condition interaction test (paired-difference Student/Welch t-test
#     and exact C(12,6)=924 animal-level permutation) across the 12 mice contributing both Soleus and Tibialis Anterior.

suppressPackageStartupMessages({
  library(DESeq2)
  library(dplyr)
  library(readr)
  library(jsonlite)
})

set.seed(20261127)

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

  raw_df <- read.csv(file.path(RAW_DIR, paste0(study_id, "_STAR_counts.csv")), check.names = FALSE, stringsAsFactors = FALSE)
  gene_ids <- sub("\\..*$", "", raw_df[[1]])
  mat <- as.matrix(raw_df[, -1])
  rownames(mat) <- gene_ids
  mat <- mat[, rownames(stbl), drop = FALSE]
  mat <- round(mat)
  storage.mode(mat) <- "integer"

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

  t_res <- merge(target_genes, res_df, by = "ensembl", all.x = TRUE)
  t_res$study <- study_id
  t_res$tissue <- tissue_label

  # Downstream DESeq2 size-factor-normalized counts for exploratory 4-gene MMEJ vs 4-gene cNHEJ ratio
  norm_cts <- counts(dds, normalized = TRUE)
  mmej_ids <- target_genes$ensembl[target_genes$pathway == "MMEJ"]
  cnhej_ids <- target_genes$ensembl[target_genes$pathway == "cNHEJ"]
  mmej_ids <- mmej_ids[mmej_ids %in% rownames(norm_cts)]
  cnhej_ids <- cnhej_ids[cnhej_ids %in% rownames(norm_cts)]

  eps <- 0.5
  mmej_score <- apply(norm_cts[mmej_ids, , drop = FALSE], 2, function(x) exp(mean(log(x + eps))))
  cnhej_score <- apply(norm_cts[cnhej_ids, , drop = FALSE], 2, function(x) exp(mean(log(x + eps))))
  ratio_mmej_cnhej <- mmej_score / cnhej_score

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

  flt_r <- sample_ratio_df$R_MMEJ_cNHEJ[sample_ratio_df$condition == "Space.Flight"]
  gc_r <- sample_ratio_df$R_MMEJ_cNHEJ[sample_ratio_df$condition == "Ground.Control"]
  wt <- wilcox.test(flt_r, gc_r, exact = TRUE)
  tt <- t.test(log2(flt_r), log2(gc_r))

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
    log2_R_diff = mean(log2(flt_r)) - mean(log2(gc_r)),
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

# Formal within-animal paired tissue-by-condition interaction test on log2(R_MMEJ_cNHEJ)
# In Rodent Research-1, the exact same 12 mice (Flight: M23-M28; Ground: M33-M38) contribute
# both soleus (OSD-104) and tibialis anterior (OSD-105). The experimental unit is the animal.
all_samples$log2_R <- log2(all_samples$R_MMEJ_cNHEJ)
all_samples$mouse_id <- sub(".*_(M[0-9]+)$", "\\1", all_samples$sample_id)
all_samples$tissue_f <- factor(all_samples$tissue, levels = c("Mouse_Tibialis_Anterior", "Mouse_Soleus"))
all_samples$cond_f <- factor(all_samples$condition, levels = c("Ground.Control", "Space.Flight"))

sol_df <- all_samples[all_samples$tissue == "Mouse_Soleus", ]
ta_df <- all_samples[all_samples$tissue == "Mouse_Tibialis_Anterior", ]
paired_df <- merge(
  sol_df[, c("mouse_id", "condition", "log2_R")],
  ta_df[, c("mouse_id", "condition", "log2_R")],
  by = c("mouse_id", "condition"),
  suffixes = c("_soleus", "_ta")
)
stopifnot(nrow(paired_df) == 12)
paired_df$delta_sol_minus_ta <- paired_df$log2_R_soleus - paired_df$log2_R_ta

flt_delta <- paired_df$delta_sol_minus_ta[paired_df$condition == "Space.Flight"]
gc_delta <- paired_df$delta_sol_minus_ta[paired_df$condition == "Ground.Control"]
obs_did <- mean(flt_delta) - mean(gc_delta)

# Balanced animal-blocked split-plot / paired-difference two-sample Student t-test (df = 10)
tt_stud <- t.test(flt_delta, gc_delta, var.equal = TRUE)
tt_welch <- t.test(flt_delta, gc_delta, var.equal = FALSE)

# Exact permutation test over all C(12, 6) = 924 animal-level condition assignments
all_deltas <- paired_df$delta_sol_minus_ta
combs <- combn(seq_along(all_deltas), length(flt_delta))
perm_dids <- apply(combs, 2, function(idx) mean(all_deltas[idx]) - mean(all_deltas[-idx]))
n_ge <- sum(abs(perm_dids) >= abs(obs_did) - 1e-12)
exact_perm_p <- n_ge / ncol(combs)

interaction_df <- data.frame(
  contrast = "Soleus_vs_TA_x_SpaceFlight_vs_GroundControl_PairedAnimal",
  metric = "within_animal_delta_log2(R_MMEJ_cNHEJ)_DESeq2_sizefactor_4v4",
  n_animals_flt = length(flt_delta),
  n_animals_gc = length(gc_delta),
  soleus_log2_diff = mean(sol_df$log2_R[sol_df$condition == "Space.Flight"]) - mean(sol_df$log2_R[sol_df$condition == "Ground.Control"]),
  ta_log2_diff = mean(ta_df$log2_R[ta_df$condition == "Space.Flight"]) - mean(ta_df$log2_R[ta_df$condition == "Ground.Control"]),
  flt_within_animal_delta_mean = mean(flt_delta),
  flt_within_animal_delta_sd = sd(flt_delta),
  gc_within_animal_delta_mean = mean(gc_delta),
  gc_within_animal_delta_sd = sd(gc_delta),
  interaction_log2_did = obs_did,
  interaction_se = as.numeric(tt_stud$stderr),
  interaction_t_paired = as.numeric(tt_stud$statistic),
  interaction_df_paired = as.numeric(tt_stud$parameter),
  interaction_student_p = as.numeric(tt_stud$p.value),
  interaction_welch_p = as.numeric(tt_welch$p.value),
  interaction_exact_animal_perm_ge = n_ge,
  interaction_exact_animal_perm_total = ncol(combs),
  interaction_exact_animal_perm_p = exact_perm_p,
  stringsAsFactors = FALSE
)

write_csv(all_targets, file.path(OUT_DIR, "m3_rodent_deseq2_targets.csv"))
write_csv(all_samples, file.path(OUT_DIR, "m3_rodent_mmej_cnhej_samples.csv"))
write_csv(all_summary, file.path(OUT_DIR, "m3_rodent_deseq2_summary.csv"))
write_csv(interaction_df, file.path(OUT_DIR, "m3_rodent_tissue_interaction.csv"))

cat("\n=== Summary of Segregated Rodent DESeq2 & R_MMEJ/cNHEJ ===\n")
print(all_summary)
cat("\n=== Formal Within-Animal Paired Tissue x Condition Interaction Test (Soleus vs TA, N=12 mice) ===\n")
print(interaction_df)
