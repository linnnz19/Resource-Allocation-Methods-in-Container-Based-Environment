# To run: python phase3_moma.py -i device_spec.cfg

import yaml
import optparse
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from multiprocessing import Pool
import random

from MomaIndividual import MomaIndividual, Worker
from MomaPopulation import MomaPopulation

# --- Config Loader (Renamed to MOMA) ---
class MomaConfig:
    def __init__(self, filename):
        with open(filename, 'r') as f:
            yml = yaml.safe_load(f)
        self.dev_specs = yml.get('DeviceSpecs', {})
        self.sim = yml.get('Simulation', {})
        self.moma = yml.get('MOMA', {})
        
        self.seed = self.sim.get('randomSeed', 42)
        self.pop_size = self.moma.get('populationSize', 50)
        self.n_gen = self.moma.get('generationCount', 40)
        self.cx_prob = self.moma.get('crossoverFraction', 0.9)
        self.mut_prob = self.moma.get('mutationRate', 0.1)
        self.n_proc = self.moma.get('numProcesses', 4)

# --- Data Loading Utils ---
def load_environment(t, window_size):
    metrics = pd.read_csv("phase1_cluster_metrics.csv")
    topo = pd.read_csv("phase1_network_topology.csv")
    
    slice_df = metrics[(metrics['time'] >= t) & (metrics['time'] < t + window_size)]
    if slice_df.empty: raise ValueError("No data")
    
    avg_load = slice_df.groupby(['node', 'device_type'])[['cpu_percent', 'memory_gb']].mean().reset_index()
    nodes = avg_load.to_dict('records')
    node_map = {n['node']: i for i, n in enumerate(nodes)}
    n_nodes = len(nodes)
    
    lat_mat = np.full((n_nodes, n_nodes), 60.0)
    np.fill_diagonal(lat_mat, 0.0)
    for _, row in topo.iterrows():
        if row['from_node'] in node_map and row['to_node'] in node_map:
            u, v = node_map[row['from_node']], node_map[row['to_node']]
            lat_mat[u, v] = row['latency_ms']
            
    return nodes, lat_mat

def load_services():
    svc = pd.read_csv("phase2_microservices.csv")
    inter = pd.read_csv("phase2_service_interactions.csv")
    
    s_demands = {'cpu': svc['cpu_required'].values, 'mem': svc['memory_required'].values}
    interactions = []
    svc_map = {sid: i for i, sid in enumerate(svc['service_id'])}
    for _, row in inter.iterrows():
        if row['from_service'] in svc_map and row['to_service'] in svc_map:
            interactions.append({
                's1': svc_map[row['from_service']],
                's2': svc_map[row['to_service']],
                'cost': row['bandwidth_cost_mbps']
            })
    return len(svc), s_demands, interactions

# --- Initializer for Workers ---
def init_worker(params):
    MomaIndividual.num_nodes = params['n_nodes']
    MomaIndividual.num_services = params['n_services']
    MomaIndividual.latency_matrix = params['lat_mat']
    MomaIndividual.service_demands = params['s_demands']
    MomaIndividual.node_capacities = params['caps']
    MomaIndividual.node_bg_load = params['bg_load']
    MomaIndividual.interactions = params['interactions']

# --- Helper: Greedy Solution ---
def generate_greedy(n_svc, n_nodes, caps, curr_cpu, curr_mem, s_demands):
    assignment = [-1] * n_svc
    # Make copies to not affect global state yet
    temp_cpu = curr_cpu.copy()
    temp_mem = curr_mem.copy()
    
    for i in range(n_svc):
        best_n = -1; max_score = -999
        for n in range(n_nodes):
            rem_c = caps['cpu'][n] - temp_cpu[n]
            rem_m = caps['mem'][n] - temp_mem[n]
            if rem_c >= s_demands['cpu'][i] and rem_m >= s_demands['mem'][i]:
                score = (rem_c/caps['cpu'][n]) + (rem_m/caps['mem'][n])
                if score > max_score: max_score = score; best_n = n
        assignment[i] = best_n if best_n != -1 else random.randint(0, n_nodes-1)
        if best_n != -1:
            temp_cpu[best_n] += s_demands['cpu'][i]
            temp_mem[best_n] += s_demands['mem'][i]
    return assignment

# --- Helper: Evaluate Single Assignment (Local) ---
def evaluate_locally(assignment, worker_params):
    # Temporarily set static vars for main process calculation
    init_worker(worker_params)
    ind = MomaIndividual(assignment)
    objs, cv = ind.calculate_objectives()
    
    # Calculate Breakdown for Reporting
    # Re-calc internals to get cpu/mem std individually
    _, cur_cpu, cur_mem = ind.check_constraints()
    caps_cpu = np.where(worker_params['caps']['cpu']==0, 1, worker_params['caps']['cpu'])
    caps_mem = np.where(worker_params['caps']['mem']==0, 1, worker_params['caps']['mem'])
    cpu_std = np.std(cur_cpu / caps_cpu)
    mem_std = np.std(cur_mem / caps_mem)
    return {'comm_cost': objs[0], 'cpu_std': cpu_std, 'mem_std': mem_std}

# --- Main Logic ---
def run_comparison(cfg):
    n_svc, s_demands, interactions = load_services()
    results = []
    
    for t in range(0, 100, 5): 
        try:
            print(f"Processing Window T={t}...")
            nodes, lat_mat = load_environment(t, 5)
            n_nodes = len(nodes)
            
            # Prepare Node Caps & Load
            caps = {'cpu': [], 'mem': []}
            bg_load = {'cpu': [], 'mem': []}
            for n in nodes:
                spec = cfg.dev_specs[n['device_type']]
                caps['cpu'].append(spec['cpu_cores'])
                caps['mem'].append(spec['memory_gb'])
                bg_load['cpu'].append(spec['cpu_cores'] * n['cpu_percent'] / 100.0)
                bg_load['mem'].append(n['memory_gb'])
            
            for k in caps: caps[k] = np.array(caps[k])
            for k in bg_load: bg_load[k] = np.array(bg_load[k])

            worker_params = {
                'n_nodes': n_nodes, 'n_services': n_svc, 'lat_mat': lat_mat,
                's_demands': s_demands, 'caps': caps, 'bg_load': bg_load,
                'interactions': interactions
            }
            
            # 1. Run Greedy (Baseline)
            greedy_assign = generate_greedy(n_svc, n_nodes, caps, bg_load['cpu'], bg_load['mem'], s_demands)
            greedy_metrics = evaluate_locally(greedy_assign, worker_params)
            
            # 2. Run MOMA (Seeded)
            pool = Pool(processes=cfg.n_proc, initializer=init_worker, initargs=(worker_params,))
            pop = MomaPopulation(0)
            
            # Seed with Greedy
            pop.append(MomaIndividual(greedy_assign))
            # Random fill
            for _ in range(cfg.pop_size - 1): pop.append(MomaIndividual())
            
            pop.evaluateFitness(pool)
            pop.survivor_selection(cfg.pop_size)
            
            for gen in range(cfg.n_gen):
                offspring = pop.binary_tournament(cfg.pop_size)
                next_gen = MomaPopulation()
                for i in range(0, cfg.pop_size, 2):
                    p1, p2 = offspring[i], offspring[i+1]
                    if random.random() < cfg.cx_prob:
                        c1, c2 = p1.crossover(p2)
                    else:
                        c1, c2 = MomaIndividual(p1.assignment), MomaIndividual(p2.assignment)
                    next_gen.append(c1); next_gen.append(c2)
                
                for ind in next_gen: ind.mutate(cfg.mut_prob)
                next_gen.evaluateFitness(pool)
                pop.extend(next_gen)
                pop.survivor_selection(cfg.pop_size)
            
            pool.close(); pool.join()
            
            # Select Best MOMA
            valid_inds = [ind for ind in pop if ind.cv == 0]
            if not valid_inds: valid_inds = pop.population # Fallback
            
            fits = np.array([ind.objectives for ind in valid_inds])
            f_min, f_max = fits.min(axis=0), fits.max(axis=0)
            denom = f_max - f_min; denom[denom==0]=1.0
            f_norm = (fits - f_min) / denom
            
            # Weighted Selection (50% Cost / 50% Balance)
            weights = np.array([0.5, 0.5])
            best_idx = np.argmin(np.sum(f_norm * weights, axis=1))
            best_moma_assign = valid_inds[best_idx].assignment
            moma_metrics = evaluate_locally(best_moma_assign, worker_params)
            
            print(f"  Greedy Cost: {greedy_metrics['comm_cost']:.0f} | MOMA Cost: {moma_metrics['comm_cost']:.0f}")

            results.append({
                'time': t,
                'greedy_cpu_std': greedy_metrics['cpu_std'],
                'greedy_mem_std': greedy_metrics['mem_std'],
                'greedy_comm': greedy_metrics['comm_cost'],
                'moma_cpu_std': moma_metrics['cpu_std'],
                'moma_mem_std': moma_metrics['mem_std'],
                'moma_comm': moma_metrics['comm_cost']
            })

        except Exception as e:
            print(f"Error at T={t}: {e}")
            break
            
    return pd.DataFrame(results)

def plot_results(df):
    greedy_style = {'color': '#4682B4', 'marker': 'v', 'linestyle': '--', 'label': 'Greedy', 'alpha': 0.7}
    moma_style = {'color': '#DC143C', 'marker': 'o', 'linestyle': '-', 'label': 'MOMA (Seeded)'}
    
    # 1. CPU Std
    plt.figure(figsize=(10,6))
    plt.plot(df['time'], df['greedy_cpu_std'], **greedy_style)
    plt.plot(df['time'], df['moma_cpu_std'], **moma_style)
    plt.title('(a) Computing Resource Balance Comparison')
    plt.ylabel('Std Dev CPU'); plt.grid(True, alpha=0.3); plt.legend()
    plt.savefig("comparison_cpu.png")
    
    # 2. Mem Std
    plt.figure(figsize=(10,6))
    plt.plot(df['time'], df['greedy_mem_std'], **greedy_style)
    plt.plot(df['time'], df['moma_mem_std'], **moma_style)
    plt.title('(b) Memory Resource Balance Comparison')
    plt.ylabel('Std Dev Mem'); plt.grid(True, alpha=0.3); plt.legend()
    plt.savefig("comparison_mem.png")
    
    # 3. Cost
    plt.figure(figsize=(10,6))
    plt.plot(df['time'], df['greedy_comm'], **greedy_style)
    plt.plot(df['time'], df['moma_comm'], **moma_style)
    plt.title('(c) Communication Cost Comparison')
    plt.ylabel('Cost (Mbps*ms)'); plt.grid(True, alpha=0.3); plt.legend()
    plt.savefig("comparison_cost.png")
    print("Plots saved.")

if __name__ == "__main__":
    parser = optparse.OptionParser()
    parser.add_option("-i", "--input", dest="input", default="phase3_moma.cfg")
    (opts, args) = parser.parse_args()
    
    cfg = MomaConfig(opts.input)
    
    # 【新增這兩行】強制固定隨機種子，確保 Greedy 和 MOMA 每次跑都一樣
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    
    df = run_comparison(cfg)
    df.to_csv("comparison_results.csv", index=False)
    plot_results(df)