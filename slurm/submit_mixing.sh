#!/bin/bash
# Submit all jobs of this phase.  Run from the project root: bash slurm/submit_mixing.sh
mkdir -p logs results
sbatch slurm/jobs/tr_product_toric-L8_depolarizing_xz_s43.sh
sbatch slurm/jobs/tr_product_toric-L8_depolarizing_xz_s44.sh
sbatch slurm/jobs/tr_product_toric-L8_depolarizing_xz_abl-mixI.sh
sbatch slurm/jobs/tr_product_toric-L8_depolarizing_xz_abl-mixI_s43.sh
sbatch slurm/jobs/tr_product_toric-L8_depolarizing_xz_abl-mixI_s44.sh
sbatch slurm/jobs/tr_product_hgp-625_depolarizing_xz_s43.sh
sbatch slurm/jobs/tr_product_hgp-625_depolarizing_xz_s44.sh
sbatch slurm/jobs/tr_product_hgp-625_depolarizing_xz_abl-mixI.sh
sbatch slurm/jobs/tr_product_hgp-625_depolarizing_xz_abl-mixI_s43.sh
sbatch slurm/jobs/tr_product_hgp-625_depolarizing_xz_abl-mixI_s44.sh
