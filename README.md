# MOMA: Dynamic Allocation Algorithm for Microservices

## Overview
This repository contains the implementation of **The MOMA Dynamic Allocation Algorithm**, developed as part of our Evolutionary Computation Final Project. We implemented a Multi-Objective Evolutionary Algorithm based on NSGA-II to optimize the placement and resource allocation of microservices across a cluster.

## Objective Functions & Hardware Constraints
The algorithm is designed to balance multiple conflicting objectives while strictly adhering to hardware limitations:

*   **Minimize Communication Cost:** Calculates the total bandwidth cost multiplied by latency for all interacting microservices.
*   **Maximize Load Balance:** Calculates the standard deviation of CPU and Memory usage across all nodes to ensure the workload is evenly distributed.
*   **Hardware Constraints:** Calculates the Constraint Violation (CV). If a solution assigns more workload to a node than its physical capacity allows, the CV becomes positive, and the solution is heavily penalized.

---

## System Architecture & Data Pipeline
Our system architecture consists of a three-phase automated data pipeline that simulates a realistic edge-cloud environment:

1.  **Phase 1: Heterogeneous Cluster Simulation (`phase1_cluster_sim.py`)**
    *   Simulates a heterogeneous computing environment (PCs, Raspberry Pis, Jetson Nanos) utilizing configurations from `device_spec.cfg`.
    *   Generates dynamic, time-series node-level resource monitoring data (CPU, Memory, Bandwidth) similar to Grafana metrics.
    *   Constructs an inter-node network topology matrix defining realistic network latencies based on device tiers.

2.  **Phase 2: Microservice Modeling (`phase2_microservice_sim.py`)**
    *   Generates a suite of microservices (e.g., Web Frontend, Database, ML Inference) with distinct CPU, Memory, and Bandwidth requirements.
    *   Builds a service interaction matrix that defines the communication frequencies and bandwidth costs between dependent microservices.

3.  **Phase 3: Dynamic Allocation Optimization**
    *   The MOMA engine ingests the environment and microservice CSV data from Phase 1 and 2.
    *   It slices the cluster metrics into time windows and dynamically calculates the optimal placement for all microservices in the current state to balance load and reduce communication overhead.

---

## Evolutionary Algorithm Mechanics

Given that our problem requires discrete integer encoding (where each gene represents a specific Node ID), traditional evolutionary operators had to be completely redesigned.

### 1. Mask Generation Uniform Crossover
Standard arithmetic crossover is invalid for discrete Node IDs. To resolve this, we implemented a Mask Generation Uniform Crossover:
*   We generate a random Boolean Mask.
*   If the mask is `True`, the child inherits the gene from Parent A.
*   If the mask is `False`, the child inherits the gene from Parent B.
*   **Result:** This allows the algorithm to recombine optimal sub-structures from both parents without breaking the integer encoding.

### 2. Swap Mutation
To prevent the algorithm from getting trapped in local optima, we designed a Swap Mutation mechanism. Traditional sigma mutation (adding numerical noise) cannot be applied to discrete Node IDs. 
*   When triggered, the algorithm randomly selects two microservices in the list and simply swaps their host nodes. 
*   **Result:** This introduces necessary perturbations to explore the search space while ensuring the resulting solution remains structurally valid.

### 3. Selection Mechanisms
We utilize two primary selection mechanisms to drive evolution and maintain elitism:
*   **Parent Selection (Binary Tournament):** Two individuals are randomly picked and compared. The winner is decided first by Rank (Pareto Dominance), and then by Crowding Distance (Diversity) to ensure superior genes reproduce.
*   **Survivor Selection:** Parents and offspring are combined into a single pool. The next generation is filled starting from Rank 1 downwards. If a rank cannot fit entirely, Crowding Distance is used to retain the most diverse individuals, ensuring our best solutions are never lost.

---

## Benchmark: Smart Greedy Algorithm
To validate MOMA's effectiveness, we implemented a **Smart Greedy Algorithm** as our baseline benchmark. 
*   **Mechanism:** It utilizes a "Best Fit Strategy," scanning all nodes and assigning each service to the node with the most remaining resources.
*   **Trade-off:** While this naturally creates a highly balanced system for CPU and Memory, it places services one by one without considering global Communication Costs. Defeating this algorithm in both load balance and communication cost demonstrates MOMA's superiority.

---

## Performance Metrics & Results

*   **Load Balancing:** MOMA consistently achieves a lower or equivalent standard deviation in resource usage compared to the highly optimized Smart Greedy baseline.
*   **Communication Cost:** MOMA significantly outperforms the baseline by effectively mitigating communication penalties that occur when hardware constraints are exceeded.
*   **Constraint Handling:** *(Note: Please insert your explanation here regarding how MOMA specifically handles and respects these constraints.)*

---

## Automated Batch Testing

To facilitate rapid testing and evaluation, we developed an automated shell script. This allows users to easily run batch experiments with different random seeds and parameters using a single command.

### How to Run
1. Install and open **Git Bash**.
2. Navigate to the project directory in the bash terminal.
3. Execute the shell command:
   ```bash
   sh MomaShell.sh
