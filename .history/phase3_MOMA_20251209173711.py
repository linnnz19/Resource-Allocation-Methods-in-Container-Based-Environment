# To run: python phase3_pymoo.py -i device_spec.cfg

import numpy as np
import pandas as pd
import yaml
import optparse
import sys
import matplotlib.pyplot as plt

# Pymoo imports
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.termination import get_termination
from pymoo.optimize import minimize
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.operators.sampling.rnd import IntegerRandomSampling

# -----------------------------
# 1. Config & Data Loading (Shared)
# -----------------------------
class Phase3Config:
    def __init__(self, inFileName):
        with open(inFileName, 'r') as f:
            yml = yaml.safe_load(f)
        self.deviceSpecs = yml.get('DeviceSpecs', {})
        self.randomSeed = yml.get('Simulation', {}).get('randomSeed', 42)

def load_data_slice(start_time, window_size):
    """Load background load and topology for a specific time window"""
    metrics_df = pd.read_csv("phase1_cluster_metrics.csv")
    net_df = pd.read_csv("phase1_network_topology.csv")
    
    slice_df = metrics_df[(metrics_df['time'] >= start_time) & 
                          (metrics_df['time'] < start_time + window_size)].copy()
    
    if slice_df.empty:
        raise ValueError(f"No data for window {start_time}-{start_time+window_size}")

    # Calculate average background load
    group = slice_df.groupby(['cluster', 'node', 'device_type'])[
        ['cpu_percent', 'memory_gb', 'bandwidth_mbps']
    ].mean().reset_index()

    nodes = []
    for _, row in group.iterrows():
        nodes.append({
            "name": row['node'],
            "cluster": int(row['cluster']),
            "device_type": row['device_type'],
            "bg_cpu_percent": float(row['cpu_percent']),
            "bg_memory_gb": float(row['memory_gb']),
            "bg_bandwidth_mbps": float(row['bandwidth_mbps']),
        })

    # Build Latency Matrix
    node_name_to_idx = {n["name"]: i for i, n in enumerate(nodes)}
    num_nodes = len(nodes)
    latency_matrix = np.zeros((num_nodes, num_nodes))
    
    for _, row in net_df.iterrows():
        fn, tn = row['from_node'], row['to_node']
        if fn in node_name_to_idx and tn in node_name_to_idx:
            latency_matrix[node_name_to_idx[fn], node_name_to_idx[tn]] = row['latency_ms']
            
    # Fill missing links with high penalty
    for i in range(num_nodes):
        for j in range(num_nodes):
            if i != j and latency_matrix[i, j] <= 0:
                latency_matrix[i, j] = 60.0

    return nodes, latency_matrix, node_name_to_idx

def load_microservices():
    """Load service definitions and interaction demands"""
    services_df = pd.read_csv("phase2_microservices.csv")
    interactions_df = pd.read_csv("phase2_service_interactions.csv")
    return services_df, interactions_df

# -----------------------------
# 2. Unified Evaluator (Core Logic)
# -----------------------------
class ClusterEvaluator:
    def __init__(self, cfg, nodes, services_df, interactions_df, latency_matrix):
        self.num_nodes = len(nodes)
        self.num_services = len(services_df)
        self.latency_matrix = latency_matrix
        self.services_df = services_df
        
        # Initialize Capacities & Background Load
        self.caps = {'cpu': [], 'mem': []}
        self.bg_load = {'cpu': [], 'mem': []}
        
        for n in nodes:
            spec = cfg.deviceSpecs[n['device_type']]
            cap_cpu = float(spec['cpu_cores'])
            cap_mem = float(spec['memory_gb'])
            
            self.caps['cpu'].append(cap_cpu)
            self.caps['mem'].append(cap_mem)
            
            # Convert background % to absolute values
            bg_cpu = cap_cpu * (n['bg_cpu_percent'] / 100.0)
            self.bg_load['cpu'].append(bg_cpu)
            self.bg_load['mem'].append(n['bg_memory_gb'])
            
        self.caps['cpu'] = np.array(self.caps['cpu'])
        self.caps['mem'] = np.array(self.caps['mem'])
        self.bg_load['cpu'] = np.array(self.bg_load['cpu'])
        self.bg_load['mem'] = np.array(self.bg_load['mem'])
        
        # Service Demands
        self.s_cpu = services_df['cpu_required'].values
        self.s_mem = services_df['memory_required'].values
        
        # Interaction Map
        self.interactions = []
        svc_map = {sid: i for i, sid in enumerate(services_df['service_id'])}
        for _, row in interactions_df.iterrows():
            if row['from_service'] in svc_map and row['to_service'] in svc_map:
                self.interactions.append({
                    's1': svc_map[row['from_service']],
                    's2': svc_map[row['to_service']],
                    'cost': float(row['bandwidth_cost_mbps'])
                })

    def generate_greedy_assignment(self):
        """
        Generates a baseline solution using Greedy logic (Best Fit).
        Criteria: Maximize (Remaining Resource %)
        """
        assignment = [-1] * self.num_services
        current_load = {'cpu': self.bg_load['cpu'].copy(), 'mem': self.bg_load['mem'].copy()}
        
        for i in range(self.num_services):
            req_cpu = self.s_cpu[i]
            req_mem = self.s_mem[i]
            best_node = -1
            max_score = -float('inf')
            
            for n in range(self.num_nodes):
                rem_cpu = self.caps['cpu'][n] - current_load['cpu'][n]
                rem_mem = self.caps['mem'][n] - current_load['mem'][n]
                
                # Hard Constraint Check for Greedy
                if rem_cpu < req_cpu or rem_mem < req_mem:
                    continue
                
                # Score: Balance-oriented (percentage remaining)
                score = (rem_cpu / self.caps['cpu'][n]) + (rem_mem / self.caps['mem'][n])
                if score > max_score:
                    max_score = score
                    best_node = n
            
            if best_node != -1:
                assignment[i] = best_node
                current_load['cpu'][best_node] += req_cpu
                current_load['mem'][best_node] += req_mem
            else:
                # Fallback: Random node if greedy fails (Simulates "First Fit" or overflow)
                assignment[i] = np.random.randint(0, self.num_nodes)

        return np.array(assignment, dtype=int)

    def evaluate_assignment(self, assignment):
        """
        Calculates all metrics for a given assignment vector.
        Shared by both Greedy reporter and MOMA objective function.
        """
        # 1. Calculate Resource Utilization
        current_cpu = self.bg_load['cpu'].copy()
        current_mem = self.bg_load['mem'].copy()
        
        for s_idx, n_idx in enumerate(assignment):
            current_cpu[n_idx] += self.s_cpu[s_idx]
            current_mem[n_idx] += self.s_mem[s_idx]
            
        # 2. Check Constraints (CV)
        cv_cpu = np.maximum(0, current_cpu - self.caps['cpu'])
        cv_mem = np.maximum(0, current_mem - self.caps['mem'])
        total_cv = np.sum(cv_cpu) + np.sum(cv_mem)
        
        # 3. Objective: Communication Cost
        comm_cost = 0.0
        for inter in self.interactions:
            n1 = assignment[inter['s1']]
            n2 = assignment[inter['s2']]
            if n1 != n2:
                comm_cost += inter['cost'] * self.latency_matrix[n1, n2]
        
        # 4. Objective: Load Balance (Std Dev)
        # Normalize: Usage / Capacity
        cpu_util = current_cpu / self.caps['cpu']
        mem_util = current_mem / self.caps['mem']
        
        cpu_std = np.std(cpu_util)
        mem_std = np.std(mem_util)
        
        # Combined balance score (for optimization)
        balance_score = (cpu_std + mem_std) / 2.0
        
        metrics = {
            'cpu_std': cpu_std,
            'mem_std': mem_std,
            'comm_cost': comm_cost,
            'is_feasible': (total_cv == 0)
        }
        
        return comm_cost, balance_score, total_cv, metrics

# -----------------------------
# 3. MOMA Problem Wrapper
# -----------------------------
class MomaProblem(ElementwiseProblem):
    def __init__(self, evaluator):
        self.evaluator = evaluator
        super().__init__(n_var=evaluator.num_services, n_obj=2, n_ieq_constr=1,
                         xl=0, xu=evaluator.num_nodes-1, vtype=int)

    def _evaluate(self, x, out, *args, **kwargs):
        assignment = x.astype(int)
        comm, bal, cv, _ = self.evaluator.evaluate_assignment(assignment)
        
        # Objectives: Minimize Cost, Minimize Imbalance (Std Dev)
        out["F"] = [comm, bal]
        # Constraint: CV <= 0
        out["G"] = [cv]

# -----------------------------
# 4. Main Optimization Loop
# -----------------------------
def run_comparison(cfg, s_df, i_df):
    TOTAL_STEPS = 100
    WINDOW_SIZE = 5
    
    # MOMA Parameters
    POP_SIZE = 100
    N_GEN = 100
    
    results = []
    
    for t in range(0, TOTAL_STEPS, WINDOW_SIZE):
        try:
            # A. Load Environment
            nodes, lat_mat, _ = load_data_slice(t, WINDOW_SIZE)
            evaluator = ClusterEvaluator(cfg, nodes, s_df, i_df, lat_mat)
            
            # -------------------------------------------------
            # B. Run Greedy (Baseline)
            # -------------------------------------------------
            greedy_assignment = evaluator.generate_greedy_assignment()
            _, _, _, greedy_metrics = evaluator.evaluate_assignment(greedy_assignment)
            
            # -------------------------------------------------
            # C. Run MOMA (NSGA-II with Seeding)
            # -------------------------------------------------
            problem = MomaProblem(evaluator)
            
            # C1. Create Seeded Population
            # 1 Greedy Solution + (POP_SIZE-1) Random Solutions
            random_pop = np.random.randint(0, evaluator.num_nodes, (POP_SIZE - 1, evaluator.num_services))
            initial_X = np.vstack([greedy_assignment, random_pop])
            
            # C2. Configure Algorithm
            algorithm = NSGA2(
                pop_size=POP_SIZE,
                sampling=initial_X,  # <--- SEEDING HAPPENS HERE
                crossover=SBX(prob=0.9, eta=15, vtype=float, repair=RoundingRepair()),
                mutation=PM(prob=0.01, eta=20, vtype=float, repair=RoundingRepair()),
                eliminate_duplicates=True
            )
            
            # C3. Execute Optimization
            res = minimize(problem, algorithm, get_termination("n_gen", N_GEN), verbose=False)
            
            # C4. Select Best MOMA Solution (Weighted Trade-off)
            if res.F is not None and len(res.F) > 0:
                F = res.F
                # Normalize results to pick the best trade-off
                F_min, F_max = F.min(axis=0), F.max(axis=0)
                denom = F_max - F_min
                denom[denom == 0] = 1.0
                F_norm = (F - F_min) / denom
                
                # Weight: Equal importance or prefer cost?
                # Using [0.5, 0.5] ensures we beat Greedy in cost while keeping balance
                weights = np.array([0.5, 0.5]) 
                dist = np.sum(F_norm * weights, axis=1)
                best_idx = np.argmin(dist)
                
                best_X = res.X[best_idx].astype(int)
                _, _, _, moma_metrics = evaluator.evaluate_assignment(best_X)
            else:
                # Fallback if MOMA fails (rare)
                moma_metrics = greedy_metrics
            
            # -------------------------------------------------
            # D. Record Data
            # -------------------------------------------------
            results.append({
                'time': t,
                # Greedy Stats
                'greedy_cpu_std': greedy_metrics['cpu_std'],
                'greedy_mem_std': greedy_metrics['mem_std'],
                'greedy_comm': greedy_metrics['comm_cost'],
                # MOMA Stats
                'moma_cpu_std': moma_metrics['cpu_std'],
                'moma_mem_std': moma_metrics['mem_std'],
                'moma_comm': moma_metrics['comm_cost']
            })
            
            print(f"Window {t}: "
                  f"Greedy Cost={greedy_metrics['comm_cost']:.0f}, Std={greedy_metrics['cpu_std']:.3f} | "
                  f"MOMA Cost={moma_metrics['comm_cost']:.0f}, Std={moma_metrics['cpu_std']:.3f}")
            
        except ValueError:
            break
            
    return pd.DataFrame(results)

# -----------------------------
# 5. Visualization (Comparison Plots)
# -----------------------------
def plot_comparisons(df):
    """Generate 3 Comparison Plots"""
    
    # Style Config
    greedy_style = {'color': '#4682B4', 'marker': 'v', 'linestyle': '--', 'label': 'Greedy', 'alpha': 0.7}
    moma_style = {'color': '#DC143C', 'marker': 'o', 'linestyle': '-', 'label': 'MOMA (Seeded)'}
    
    fig_size = (10, 6)
    
    # Plot 1: CPU Std Dev Comparison
    plt.figure(figsize=fig_size)
    plt.plot(df['time'], df['greedy_cpu_std'], **greedy_style)
    plt.plot(df['time'], df['moma_cpu_std'], **moma_style)
    plt.title('(a) Computing Resource Balance Comparison', fontsize=14)
    plt.xlabel('Time Window', fontsize=12)
    plt.ylabel('Std Dev in CPU Utilization', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("comparison_cpu_std.png", dpi=300)
    
    # Plot 2: Memory Std Dev Comparison
    plt.figure(figsize=fig_size)
    plt.plot(df['time'], df['greedy_mem_std'], **greedy_style)
    plt.plot(df['time'], df['moma_mem_std'], **moma_style)
    plt.title('(b) Memory Resource Balance Comparison', fontsize=14)
    plt.xlabel('Time Window', fontsize=12)
    plt.ylabel('Std Dev in Memory Utilization', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("comparison_mem_std.png", dpi=300)
    
    # Plot 3: Comm Cost Comparison
    plt.figure(figsize=fig_size)
    plt.plot(df['time'], df['greedy_comm'], **greedy_style)
    plt.plot(df['time'], df['moma_comm'], **moma_style)
    plt.title('(c) Communication Overhead Comparison', fontsize=14)
    plt.xlabel('Time Window', fontsize=12)
    plt.ylabel('Total Network Cost (Mbps * ms)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("comparison_comm_cost.png", dpi=300)
    
    print("\nSaved comparison plots: comparison_cpu_std.png, comparison_mem_std.png, comparison_comm_cost.png")

# -----------------------------
# Main Entry
# -----------------------------
def main():
    print("="*80)
    print("PHASE 3: Greedy vs. MOMA (Seeded) Comparison")
    print("="*80)
    
    parser = optparse.OptionParser()
    parser.add_option("-i", "--input", dest="inputFileName", default="simulation.cfg")
    (options, args) = parser.parse_args()
    
    cfg = Phase3Config(options.inputFileName)
    s_df, i_df = load_microservices()
    
    # Run Comparison Logic
    results_df = run_comparison(cfg, s_df, i_df)
    
    # Save CSV
    results_df.to_csv("comparison_results.csv", index=False)
    print("\nData saved to comparison_results.csv")
    
    # Generate Plots
    plot_comparisons(results_df)

if __name__ == "__main__":
    main()