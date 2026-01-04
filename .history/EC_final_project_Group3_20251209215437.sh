#!/bin/bash

# Force Python to print output immediately (disable buffering)
export PYTHONUNBUFFERED=1

echo "=========================================="
echo "       MOMA Project Automation"
echo "       Group 3 - EC Final Project"
echo "=========================================="

# 1. Initialize Directories
echo "[Init] Creating output directories..."
mkdir -p Phase1_Output
mkdir -p Phase2_Output
mkdir -p Phase3_Output

# ------------------------------------------
# Phase 1: Cluster Simulation
# ------------------------------------------
# Generates: phase1_cluster_metrics.csv, phase1_network_topology.csv
echo ""
echo "[Phase 1] Running Cluster Simulation..."
# [CHECKED] Filename is correct
python phase1_cluster_sim.py -i device_spec.cfg

# ------------------------------------------
# Phase 2: Microservice Simulation
# ------------------------------------------
# Generates: phase2_microservices.csv, phase2_service_interactions.csv
echo ""
echo "[Phase 2] Running Microservice Simulation..."
# [CHECKED] Filename is correct
python phase2_microservice_sim.py -i device_spec.cfg

# ------------------------------------------
# Phase 3: MOMA Optimization (Manual)
# ------------------------------------------
# Reads Phase 1 & 2 CSVs from the current directory.
# Generates: phase3_*.csv and phase3_*.png
echo ""
echo "[Phase 3] Running MOMA Optimization..."
# [CHECKED] Filename is correct
python phase3_moma.py -i device_spec.cfg

# ------------------------------------------
# File Organization (Cleanup)
# ------------------------------------------
echo ""
echo "[Cleanup] Moving files to respective folders..."

# Move Phase 1 Output (-f forces overwrite if file exists)
mv -f phase1_cluster_metrics.csv Phase1_Output/
mv -f phase1_network_topology.csv Phase1_Output/
mv -f phase1_heterogeneous_clusters.png Phase1_Output/

# Move Phase 2 Output
mv -f phase2_microservices.csv Phase2_Output/
mv -f phase2_service_interactions.csv Phase2_Output/
mv -f phase2_microservices.png Phase2_Output/
mv -f phase2_interactions.png Phase2_Output/

# Move Phase 3 Output
mv -f phase3_comparison_results.csv Phase3_Output/
mv -f phase3_detailed_allocations.csv Phase3_Output/
mv -f phase3_node_load_details.csv Phase3_Output/
mv -f phase3_comparison_cpu.png Phase3_Output/
mv -f phase3_comparison_mem.png Phase3_Output/
mv -f phase3_comparison_cost.png Phase3_Output/

echo ""
echo "=========================================="
echo "             ALL DONE!"
echo "=========================================="