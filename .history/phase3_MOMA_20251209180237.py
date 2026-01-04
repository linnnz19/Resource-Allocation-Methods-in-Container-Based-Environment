# To run: python phase3_MOMA.py -i device_spec.cfg

# phase3_manual_moma.py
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

# --- Config Loader ---
class MomaConfig:
    def __init__(self, filename):
        with open(filename, 'r') as f:
            yml = yaml.safe_load(f)
        self.dev_specs = yml.get('DeviceSpecs', {})
        self.sim = yml.get('Simulation', {})
        self.ev3 = yml.get('EV3', {})
        
        self.seed = self.sim.get('randomSeed', 42)
        self.pop_size = self.ev3.get('populationSize', 50)
        self.n_gen = self.ev3.get('generationCount', 50)
        self.cx_prob = self.ev3.get('crossoverFraction', 0.9)
        self.mut_prob = self.ev3.get('mutationRate', 0.1)
        self.n_proc = self.ev3.get('numProcesses', 4)

# --- Data Loading (Same as before) ---
def load_environment(t, window_size):
    metrics = pd.read_csv("phase1_cluster_metrics.csv")
    topo = pd.read_csv("phase1_network_topology.csv")
    
    slice_df = metrics[(metrics['time'] >= t) & (metrics['time'] < t + window_size)]
    if slice_df.empty: raise ValueError("No data")
    
    avg_load = slice_df.groupby(['node', 'device_type'])[['cpu_percent', 'memory_gb']].mean().reset_index()
    nodes = avg_load.to_dict('records')
    
    # Node Mapping
    node_map = {n['node']: i for i, n in enumerate(nodes)}
    n_nodes = len(nodes)
    
    # Latency Matrix
    lat_mat = np.full((n_nodes, n_nodes), 60.0) # Default penalty
    np.fill_diagonal(lat_mat, 0.0)
    for _, row in topo.iterrows():
        if row['from_node'] in node_map and row['to_node'] in node_map:
            u, v = node_map[row['from_node']], node_map[row['to_node']]
            lat_mat[u, v] = row['latency_ms']
            
    # Prepare data structures for Individual
    node_bg = {'cpu': [], 'mem': []}
    node_caps = {'cpu': [], 'mem': []}
    
    # We need access to Config inside here or pass specs. 
    # For simplicity, I'll reload cfg inside or assume global access. 
    # Let's assume cfg is passed or we assume standard specs map.
    # To keep it clean, we'll process capacities in main loop and pass in.
    
    return nodes, lat_mat, node_bg, node_map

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

# --- Main GA Logic ---
def run_manual_moma(cfg):
    # Load Static Service Data
    n_svc, s_demands, interactions = load_services()
    
    results = []
    
    for t in range(0, 100, 5): # Window Loop
        try:
            print(f"Processing Window T={t}...")
            # 1. Load Dynamic Environment
            nodes, lat_mat, _, _ = load_environment(t, 5)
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
            
            caps['cpu'] = np.array(caps['cpu'])
            caps['mem'] = np.array(caps['mem'])
            bg_load['cpu'] = np.array(bg_load['cpu'])
            bg_load['mem'] = np.array(bg_load['mem'])

            # 2. Setup Parallel Workers
            worker_params = {
                'n_nodes': n_nodes, 'n_services': n_svc, 'lat_mat': lat_mat,
                's_demands': s_demands, 'caps': caps, 'bg_load': bg_load,
                'interactions': interactions
            }
            # Initialize static variables in main process too (for local ops)
            init_worker(worker_params)
            
            pool = Pool(processes=cfg.n_proc, initializer=init_worker, initargs=(worker_params,))
            
            # 3. Initialize Population
            pop = MomaPopulation(0)
            
            # 3a. Greedy Seed
            # (Simplified Greedy logic here for seeding)
            greedy_assign = [-1] * n_svc
            curr_cpu = bg_load['cpu'].copy()
            curr_mem = bg_load['mem'].copy()
            for i in range(n_svc):
                best_n = -1; max_score = -999
                for n in range(n_nodes):
                    rem_c = caps['cpu'][n] - curr_cpu[n]
                    rem_m = caps['mem'][n] - curr_mem[n]
                    if rem_c >= s_demands['cpu'][i] and rem_m >= s_demands['mem'][i]:
                        score = (rem_c/caps['cpu'][n]) + (rem_m/caps['mem'][n])
                        if score > max_score: max_score = score; best_n = n
                greedy_assign[i] = best_n if best_n != -1 else random.randint(0, n_nodes-1)
                if best_n != -1:
                    curr_cpu[best_n] += s_demands['cpu'][i]
                    curr_mem[best_n] += s_demands['mem'][i]
            
            pop.append(MomaIndividual(greedy_assign))
            
            # 3b. Random Individuals
            for _ in range(cfg.pop_size - 1):
                pop.append(MomaIndividual())
                
            # Evaluate Initial Pop
            pop.evaluateFitness(pool)
            pop.survivor_selection(cfg.pop_size) # To calculate rank/crowding
            
            # 4. Evolution Loop
            for gen in range(cfg.n_gen):
                # Selection
                offspring = pop.binary_tournament(cfg.pop_size)
                
                # Crossover
                next_gen = MomaPopulation()
                for i in range(0, cfg.pop_size, 2):
                    p1, p2 = offspring[i], offspring[i+1]
                    if random.random() < cfg.cx_prob:
                        c1, c2 = p1.crossover(p2)
                    else:
                        c1, c2 = MomaIndividual(p1.assignment), MomaIndividual(p2.assignment)
                    next_gen.append(c1)
                    next_gen.append(c2)
                
                # Mutation
                for ind in next_gen:
                    ind.mutate(cfg.mut_prob)
                    
                # Evaluate
                next_gen.evaluateFitness(pool)
                
                # Merge & Survivor Selection (Elitism)
                pop.extend(next_gen)
                pop.survivor_selection(cfg.pop_size)
                
            pool.close(); pool.join()
            
            # 5. Get Best Result (Weighted Sum Selection)
            # Normalize and pick best
            fits = np.array([ind.objectives for ind in pop if ind.cv == 0])
            if len(fits) > 0:
                f_min, f_max = fits.min(axis=0), fits.max(axis=0)
                denom = f_max - f_min
                denom[denom==0] = 1.0
                f_norm = (fits - f_min) / denom
                weights = np.array([0.5, 0.5])
                best_idx = np.argmin(np.sum(f_norm * weights, axis=1))
                
                best_ind = [ind for ind in pop if ind.cv == 0][best_idx]
                results.append({
                    'time': t,
                    'cost': best_ind.objectives[0],
                    'balance': best_ind.objectives[1]
                })
                print(f"  Best: Cost={best_ind.objectives[0]:.1f}, Bal={best_ind.objectives[1]:.3f}")
            else:
                print("  No feasible solution.")

        except Exception as e:
            print(f"Error at T={t}: {e}")
            break
            
    # Save Results
    pd.DataFrame(results).to_csv("manual_moma_results.csv", index=False)
    print("Done! Saved manual_moma_results.csv")

if __name__ == "__main__":
    parser = optparse.OptionParser()
    parser.add_option("-i", "--input", dest="input", default="phase3_moma.cfg")
    (opts, args) = parser.parse_args()
    
    config = MomaConfig(opts.input)
    run_manual_moma(config)