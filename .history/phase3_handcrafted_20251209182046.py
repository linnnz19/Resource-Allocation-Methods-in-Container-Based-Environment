#
# phase3_handcrafted.py
# Hand-crafted NSGA-II with parallel fitness evaluation
# 
# To run: python phase3_handcrafted.py -i device_spec.cfg
#

import numpy as np
import pandas as pd
import yaml
import optparse
import sys
import matplotlib.pyplot as plt
from random import Random
from multiprocessing import Pool
from Individual_moma import Individual, Worker
from Population_moma import Population

# -----------------------------
# 1. Config Loading
# -----------------------------
class MOMAConfig:
    """MOMA configuration class"""
    sectionName = 'MOMA'
    options = {
        'populationSize': (int, True),
        'generationCount': (int, True),
        'crossoverProbability': (float, True),
        'mutationProbability': (float, True),
        'randomSeed': (int, True),
        'numProcesses': (int, False),
        'windowSize': (int, False),
        'totalSteps': (int, False)
    }
    
    def __init__(self, inFileName):
        with open(inFileName, 'r') as f:
            ymlcfg = yaml.safe_load(f)
        
        # Get MOMA section
        momacfg = ymlcfg.get(self.sectionName, None)
        if momacfg is None:
            raise Exception(f'Missing {self.sectionName} section in cfg file')
        
        # Parse options
        for opt in self.options:
            if opt in momacfg:
                optval = momacfg[opt]
                if type(optval) != self.options[opt][0]:
                    raise Exception(f'Parameter "{opt}" has wrong type')
                setattr(self, opt, optval)
            else:
                if self.options[opt][1]:
                    raise Exception(f'Missing mandatory parameter "{opt}"')
                else:
                    setattr(self, opt, None)
        
        # Set defaults
        if self.numProcesses is None:
            self.numProcesses = 4
        if self.windowSize is None:
            self.windowSize = 5
        if self.totalSteps is None:
            self.totalSteps = 100
        
        # Load device specs and other configs
        self.deviceSpecs = ymlcfg.get('DeviceSpecs', {})
        self.simRandomSeed = ymlcfg.get('Simulation', {}).get('randomSeed', 42)
    
    def __str__(self):
        return str(yaml.dump(self.__dict__, default_flow_style=False))


# -----------------------------
# 2. Data Loading (Same as original)
# -----------------------------
def load_data_slice(start_time, window_size):
    """Load background load and topology for a specific time window"""
    try:
        metrics_df = pd.read_csv("phase1_cluster_metrics.csv", encoding='utf-8')
    except UnicodeDecodeError:
        metrics_df = pd.read_csv("phase1_cluster_metrics.csv", encoding='latin-1')
    
    try:
        net_df = pd.read_csv("phase1_network_topology.csv", encoding='utf-8')
    except UnicodeDecodeError:
        net_df = pd.read_csv("phase1_network_topology.csv", encoding='latin-1')
    
    # Debug: Print available columns
    print(f"Available columns in metrics_df: {list(metrics_df.columns)}")
    
    # Check if required columns exist
    required_cols = ['time', 'cluster', 'node', 'device_type', 'cpu_percent', 'memory_gb', 'bandwidth_mbps']
    missing_cols = [col for col in required_cols if col not in metrics_df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in metrics CSV: {missing_cols}")
    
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
    try:
        services_df = pd.read_csv("phase2_microservices.csv", encoding='utf-8')
    except UnicodeDecodeError:
        services_df = pd.read_csv("phase2_microservices.csv", encoding='latin-1')
    
    try:
        interactions_df = pd.read_csv("phase2_service_interactions.csv", encoding='utf-8')
    except UnicodeDecodeError:
        interactions_df = pd.read_csv("phase2_service_interactions.csv", encoding='latin-1')
    
    return services_df, interactions_df


# -----------------------------
# 3. Cluster Evaluator (Same as original)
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
        """Generate baseline greedy solution"""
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
                
                if rem_cpu < req_cpu or rem_mem < req_mem:
                    continue
                
                score = (rem_cpu / self.caps['cpu'][n]) + (rem_mem / self.caps['mem'][n])
                if score > max_score:
                    max_score = score
                    best_node = n
            
            if best_node != -1:
                assignment[i] = best_node
                current_load['cpu'][best_node] += req_cpu
                current_load['mem'][best_node] += req_mem
            else:
                assignment[i] = np.random.randint(0, self.num_nodes)

        return np.array(assignment, dtype=int)

    def evaluate_assignment(self, assignment):
        """Calculate all metrics for a given assignment"""
        # Resource Utilization
        current_cpu = self.bg_load['cpu'].copy()
        current_mem = self.bg_load['mem'].copy()
        
        for s_idx, n_idx in enumerate(assignment):
            current_cpu[n_idx] += self.s_cpu[s_idx]
            current_mem[n_idx] += self.s_mem[s_idx]
        
        # Constraint Violation
        cv_cpu = np.maximum(0, current_cpu - self.caps['cpu'])
        cv_mem = np.maximum(0, current_mem - self.caps['mem'])
        total_cv = np.sum(cv_cpu) + np.sum(cv_mem)
        
        # Communication Cost
        comm_cost = 0.0
        for inter in self.interactions:
            n1 = assignment[inter['s1']]
            n2 = assignment[inter['s2']]
            if n1 != n2:
                comm_cost += inter['cost'] * self.latency_matrix[n1, n2]
        
        # Load Balance (Std Dev)
        cpu_util = current_cpu / self.caps['cpu']
        mem_util = current_mem / self.caps['mem']
        
        cpu_std = np.std(cpu_util)
        mem_std = np.std(mem_util)
        balance_score = (cpu_std + mem_std) / 2.0
        
        metrics = {
            'cpu_std': cpu_std,
            'mem_std': mem_std,
            'comm_cost': comm_cost,
            'is_feasible': (total_cv == 0)
        }
        
        return comm_cost, balance_score, total_cv, metrics


# -----------------------------
# 4. Worker Initialization
# -----------------------------
def init_worker_moma(evaluator):
    """Initialize class variables in worker processes"""
    Individual.evaluator = evaluator


# -----------------------------
# 5. Print Statistics
# -----------------------------
def print_stats(population, gen):
    """Print generation statistics"""
    print(f'\n=== Generation {gen} ===')
    
    # Get Pareto front
    pareto_front = population.get_pareto_front()
    
    print(f'Population size: {len(population)}')
    print(f'Pareto front size: {len(pareto_front)}')
    
    if len(pareto_front) > 0:
        # Find best solutions
        costs = [ind.objectives[0] for ind in pareto_front]
        balances = [ind.objectives[1] for ind in pareto_front]
        
        best_cost_idx = np.argmin(costs)
        best_balance_idx = np.argmin(balances)
        
        print(f'\nBest Cost Solution:')
        print(f'  Cost: {costs[best_cost_idx]:.2f}')
        print(f'  Balance: {balances[best_cost_idx]:.4f}')
        
        print(f'\nBest Balance Solution:')
        print(f'  Cost: {costs[best_balance_idx]:.2f}')
        print(f'  Balance: {balances[best_balance_idx]:.4f}')
        
        print(f'\nPareto Front Range:')
        print(f'  Cost: [{min(costs):.2f}, {max(costs):.2f}]')
        print(f'  Balance: [{min(balances):.4f}, {max(balances):.4f}]')


# -----------------------------
# 6. Main MOMA Algorithm
# -----------------------------
def run_moma(cfg, evaluator, greedy_solution=None):
    """Run MOMA NSGA-II algorithm"""
    
    # Initialize random number generators
    uniprng = Random()
    uniprng.seed(cfg.randomSeed)
    normprng = Random()
    normprng.seed(cfg.randomSeed + 101)
    
    # Set static params on classes
    Individual.uniprng = uniprng
    Individual.normprng = normprng
    Individual.evaluator = evaluator
    Individual.num_services = evaluator.num_services
    Individual.num_nodes = evaluator.num_nodes
    
    Population.uniprng = uniprng
    Population.crossover_prob = cfg.crossoverProbability
    Population.mutation_prob = cfg.mutationProbability
    
    # Create pool of worker processes
    pool = Pool(
        initializer=init_worker_moma,
        initargs=(evaluator,),
        processes=cfg.numProcesses
    )
    
    print(f'Using {cfg.numProcesses} parallel processes')
    
    # Initialize population (with greedy seeding if provided)
    population = Population(cfg.populationSize, greedy_solution)
    
    # Evaluate initial population
    population.evaluate_fitness(pool)
    
    # Initial sort and crowding distance
    fronts = population.fast_non_dominated_sort()
    for front in fronts:
        population.calculate_crowding_distance(front)
    
    print_stats(population, 0)
    
    # Evolution main loop
    for gen in range(1, cfg.generationCount + 1):
        # Create offspring
        offspring = population.create_offspring()
        
        # Environmental selection (evaluate and select)
        population.environmental_selection(offspring, pool)
        
        # Print stats every 10 generations
        if gen % 10 == 0 or gen == cfg.generationCount:
            print_stats(population, gen)
    
    # Clean up pool
    pool.close()
    pool.join()
    
    return population


# -----------------------------
# 7. Select Best Solution from Pareto Front
# -----------------------------
def select_best_solution(pareto_front, weights=[0.5, 0.5]):
    """
    Select best solution from Pareto front using weighted distance
    weights: [weight_for_cost, weight_for_balance]
    """
    if len(pareto_front) == 0:
        return None
    
    # Extract objectives
    F = np.array([ind.objectives for ind in pareto_front])
    
    # Normalize
    F_min, F_max = F.min(axis=0), F.max(axis=0)
    denom = F_max - F_min
    denom[denom == 0] = 1.0
    F_norm = (F - F_min) / denom
    
    # Calculate weighted distance
    weights = np.array(weights)
    dist = np.sum(F_norm * weights, axis=1)
    best_idx = np.argmin(dist)
    
    return pareto_front[best_idx]


# -----------------------------
# 8. Comparison Experiment
# -----------------------------
def run_comparison(cfg, s_df, i_df):
    """Run comparison between Greedy and MOMA"""
    
    results = []
    
    for t in range(0, cfg.totalSteps, cfg.windowSize):
        try:
            print(f'\n{"="*80}')
            print(f'Time Window: {t} - {t + cfg.windowSize}')
            print(f'{"="*80}')
            
            # Load environment
            nodes, lat_mat, _ = load_data_slice(t, cfg.windowSize)
            evaluator = ClusterEvaluator(cfg, nodes, s_df, i_df, lat_mat)
            
            # Run Greedy
            print('\n--- Running Greedy Baseline ---')
            greedy_assignment = evaluator.generate_greedy_assignment()
            _, _, _, greedy_metrics = evaluator.evaluate_assignment(greedy_assignment)
            
            print(f'Greedy: Cost={greedy_metrics["comm_cost"]:.2f}, '
                  f'CPU_Std={greedy_metrics["cpu_std"]:.4f}, '
                  f'Mem_Std={greedy_metrics["mem_std"]:.4f}')
            
            # Run MOMA (with greedy seeding)
            print('\n--- Running MOMA (Seeded NSGA-II) ---')
            final_population = run_moma(cfg, evaluator, greedy_assignment)
            
            # Select best MOMA solution
            pareto_front = final_population.get_pareto_front()
            best_moma = select_best_solution(pareto_front, weights=[0.5, 0.5])
            
            if best_moma:
                _, _, _, moma_metrics = evaluator.evaluate_assignment(best_moma.chromosome)
                
                print(f'\nMOMA Best: Cost={moma_metrics["comm_cost"]:.2f}, '
                      f'CPU_Std={moma_metrics["cpu_std"]:.4f}, '
                      f'Mem_Std={moma_metrics["mem_std"]:.4f}')
            else:
                moma_metrics = greedy_metrics
            
            # Record results
            results.append({
                'time': t,
                'greedy_cpu_std': greedy_metrics['cpu_std'],
                'greedy_mem_std': greedy_metrics['mem_std'],
                'greedy_comm': greedy_metrics['comm_cost'],
                'moma_cpu_std': moma_metrics['cpu_std'],
                'moma_mem_std': moma_metrics['mem_std'],
                'moma_comm': moma_metrics['comm_cost']
            })
            
        except ValueError as e:
            print(f'Skipping window {t}: {e}')
            break
    
    return pd.DataFrame(results)


# -----------------------------
# 9. Visualization
# -----------------------------
def plot_comparisons(df):
    """Generate comparison plots"""
    
    greedy_style = {'color': '#4682B4', 'marker': 'v', 'linestyle': '--', 
                    'label': 'Greedy', 'alpha': 0.7}
    moma_style = {'color': '#DC143C', 'marker': 'o', 'linestyle': '-', 
                  'label': 'MOMA (Handcrafted NSGA-II)'}
    
    fig_size = (10, 6)
    
    # Plot 1: CPU Std Dev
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
    
    # Plot 2: Memory Std Dev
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
    
    # Plot 3: Comm Cost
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
    
    print("\nSaved comparison plots:")
    print("  - comparison_cpu_std.png")
    print("  - comparison_mem_std.png")
    print("  - comparison_comm_cost.png")


# -----------------------------
# 10. Main Entry Point
# -----------------------------
def main(argv=None):
    if argv is None:
        argv = sys.argv
    
    try:
        # Parse command-line options
        parser = optparse.OptionParser()
        parser.add_option("-i", "--input", action="store", 
                         dest="inputFileName", help="input config file", 
                         default="device_spec.cfg")
        parser.add_option("-q", "--quiet", action="store_true", 
                         dest="quietMode", help="quiet mode", default=False)
        parser.add_option("-d", "--debug", action="store_true", 
                         dest="debugMode", help="debug mode", default=False)
        (options, args) = parser.parse_args(argv)
        
        # Validate options
        if options.inputFileName is None:
            raise Exception("Must specify input file name using -i or --input")
        
        # Load config
        cfg = MOMAConfig(options.inputFileName)
        
        # Print config
        print("="*80)
        print("PHASE 3: Greedy vs. MOMA (Handcrafted NSGA-II) Comparison")
        print("="*80)
        print(cfg)
        
        # Load microservices
        s_df, i_df = load_microservices()
        
        # Run comparison
        results_df = run_comparison(cfg, s_df, i_df)
        
        # Save results
        results_df.to_csv("comparison_results.csv", index=False)
        print("\n" + "="*80)
        print("Results saved to comparison_results.csv")
        
        # Generate plots
        plot_comparisons(results_df)
        
        if not options.quietMode:
            print("\n" + "="*80)
            print("MOMA Handcrafted NSGA-II Completed!")
            print("="*80)
    
    except Exception as info:
        if 'options' in vars() and options.debugMode:
            from traceback import print_exc
            print_exc()
        else:
            print(f"Error: {info}")


if __name__ == '__main__':
    main()