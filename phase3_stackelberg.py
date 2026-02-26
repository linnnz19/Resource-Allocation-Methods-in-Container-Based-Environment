# To run: python phase3_stackelberg.py -i device_spec.cfg

import yaml
import optparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random
import math
import time
from collections import deque

start_time = time.time()

# ---------------------------------------------------------
# Config Loader
# ---------------------------------------------------------
class GameConfig:
    def __init__(self, filename):
        with open(filename, 'r', encoding='utf-8') as f:
            yml = yaml.safe_load(f)
        self.dev_specs = yml.get('DeviceSpecs', {})
        self.sim = yml.get('Simulation', {})
        self.gt = yml.get('GameTheory', {}) 
        
        # 基礎參數
        self.seed = self.sim.get('randomSeed', 42)
        self.max_iter = self.gt.get('maxIterations', 150)
        self.lr_leader = self.gt.get('leaderLearningRate', 0.1)
        self.temperature = self.gt.get('temperature', 12.0)
        
        # Leader 定價策略（新增）
        self.target_util = self.gt.get('targetUtilization', 0.6)
        self.barrier_thresholds = self.gt.get('priceBarrierThresholds', [0.5, 0.75, 1.0])
        
        # Follower 效用函數權重（新增）
        weights = self.gt.get('followerWeights', {})
        self.weight_comm = weights.get('communicationCost', 0.3)
        self.weight_violation = weights.get('violationPenalty', 8000)
        self.weight_price = weights.get('priceCost', 0.3)
        self.weight_balance = weights.get('balancePenalty', 500)
        
        bonus = weights.get('balanceBonus', {})
        self.bonus_range = bonus.get('optimalRange', [0.3, 0.75])
        self.bonus_value = bonus.get('bonus', -200)
        self.bonus_penalty = bonus.get('highUtilPenalty', 300)
        
        # 收斂控制（新增）
        conv = self.gt.get('convergence', {})
        self.conv_window = conv.get('earlyStopWindow', 10)
        self.conv_threshold = conv.get('earlyStopThreshold', 5)
        self.temp_decay = conv.get('temperatureDecay', 0.96)

# ---------------------------------------------------------
# Data Loading
# ---------------------------------------------------------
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
            lat_mat[node_map[row['from_node']], node_map[row['to_node']]] = row['latency_ms']
    return nodes, lat_mat, node_map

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
    return svc, s_demands, interactions

def load_moma_results():
    """讀取 MOMA 已經跑完的結果"""
    if not os.path.exists("phase3_comparison_results.csv"):
        print("[WARNING] MOMA results not found. Please run phase3_moma.py first!")
        return None
    return pd.read_csv("phase3_comparison_results.csv")

def load_moma_allocations():
    """讀取 MOMA 的詳細分配方案"""
    if not os.path.exists("phase3_detailed_allocations.csv"):
        return None
    return pd.read_csv("phase3_detailed_allocations.csv")

# ---------------------------------------------------------
# 1. Original Simple Greedy (從 MOMA 程式碼複製)
# ---------------------------------------------------------
def generate_greedy(n_svc, n_nodes, caps, curr_cpu, curr_mem, s_demands):
    """
    原始簡單貪婪演算法：
    Strategy A: Best Fit (找最多剩餘空間的節點)
    Strategy B: Minimize Overflow (如果都超載，找超載最少的)
    """
    assignment = [-1] * n_svc
    temp_cpu = curr_cpu.copy()
    temp_mem = curr_mem.copy()
    
    for i in range(n_svc):
        best_n = -1
        max_score = -float('inf')
        feasible_found = False
        
        # Strategy A: Best Fit
        for n in range(n_nodes):
            rem_c = caps['cpu'][n] - temp_cpu[n]
            rem_m = caps['mem'][n] - temp_mem[n]
            
            if rem_c >= s_demands['cpu'][i] and rem_m >= s_demands['mem'][i]:
                score = (rem_c / caps['cpu'][n]) + (rem_m / caps['mem'][n])
                if score > max_score:
                    max_score = score
                    best_n = n
                feasible_found = True
        
        # Strategy B: Minimize Overflow
        if not feasible_found:
            min_overflow = float('inf')
            for n in range(n_nodes):
                new_c = temp_cpu[n] + s_demands['cpu'][i]
                new_m = temp_mem[n] + s_demands['mem'][i]
                over_c = max(0, new_c - caps['cpu'][n])
                over_m = max(0, new_m - caps['mem'][n])
                overflow_score = (over_c/caps['cpu'][n]) + (over_m/caps['mem'][n])
                if overflow_score < min_overflow:
                    min_overflow = overflow_score
                    best_n = n
        
        assignment[i] = best_n
        temp_cpu[best_n] += s_demands['cpu'][i]
        temp_mem[best_n] += s_demands['mem'][i]
            
    return assignment

# ---------------------------------------------------------
# 2. Improved Leader (Q-Learning風格定價)
# ---------------------------------------------------------
class ImprovedNodeLeader:
    def __init__(self, node_id, cap_cpu, cap_mem, bg_cpu, bg_mem, lr, target_util, barriers):
        self.id = node_id
        self.cap_cpu = cap_cpu
        self.cap_mem = cap_mem
        self.bg_cpu = bg_cpu
        self.bg_mem = bg_mem
        self.lr = lr
        self.target_util = target_util  # 從 config 讀取
        self.barriers = barriers        # 從 config 讀取
        self.curr_cpu = bg_cpu
        self.curr_mem = bg_mem
        self.price = 1.0
        self.price_history = deque(maxlen=5)
        self.prev_util = 0

    def update_load(self, s_cpu, s_mem):
        self.curr_cpu = self.bg_cpu + s_cpu
        self.curr_mem = self.bg_mem + s_mem

    def update_price_rl(self):
        """基於強化學習的動態定價（使用 config 參數）"""
        u_c = self.curr_cpu / self.cap_cpu if self.cap_cpu > 0 else 1.0
        u_m = self.curr_mem / self.cap_mem if self.cap_mem > 0 else 1.0
        util = max(u_c, u_m)
        
        # 價格調整
        if len(self.price_history) > 0:
            demand_change = util - self.prev_util
            if demand_change > 0 and util > self.target_util:
                price_adjustment = self.lr * (util - self.target_util) * 2
            elif demand_change < 0 and util < self.target_util:
                price_adjustment = -self.lr * (self.target_util - util) * 0.5
            else:
                price_adjustment = 0
            self.price = max(0.3, self.price + price_adjustment)
        
        # Barrier function（使用 config 中的閾值）
        b_low, b_mid, b_high = self.barriers
        
        if util < b_low:
            base_price = 0.5
        elif util < b_mid:
            base_price = 0.5 + 8 * (util - b_low) ** 2
        elif util < b_high:
            base_price = 3.0 + 40 * (util - b_mid) ** 3
        else:
            base_price = 200 + 800 * (util - b_high)
        
        self.price = 0.6 * self.price + 0.4 * base_price
        self.price = np.clip(self.price, 0.3, 2000)
        
        self.prev_util = util
        self.price_history.append(self.price)

# ---------------------------------------------------------
# 3. Improved Follower (Replicator Dynamics)
# ---------------------------------------------------------
class ImprovedServiceFollower:
    def __init__(self, svc_id, cpu, mem, n_nodes, init_node, cfg):
        self.id = svc_id
        self.cpu = cpu
        self.mem = mem
        self.n_nodes = n_nodes
        self.node_idx = init_node
        self.utility_history = {}
        self.last_utility = -float('inf')
        
        # 從 config 讀取權重
        self.w_comm = cfg.weight_comm
        self.w_violation = cfg.weight_violation
        self.w_price = cfg.weight_price
        self.w_balance = cfg.weight_balance
        self.bonus_range = cfg.bonus_range
        self.bonus_value = cfg.bonus_value
        self.bonus_penalty = cfg.bonus_penalty

    def calculate_utility(self, target_node, prices, lat_mat, interactions, assignment, params):
        # 1. 通訊成本（使用 config 權重）
        comm_cost = 0.0
        for inter in interactions:
            peer = -1
            if inter['s1'] == self.id: 
                peer = inter['s2']
            elif inter['s2'] == self.id: 
                peer = inter['s1']
            
            if peer != -1 and assignment[peer] != -1:
                latency = lat_mat[target_node, assignment[peer]]
                comm_cost += inter['cost'] * latency
        
        # 2. 資源超載懲罰（使用 config 權重）
        temp_cpu = params['bg_load']['cpu'][target_node]
        temp_mem = params['bg_load']['mem'][target_node]
        
        for s, n in enumerate(assignment):
            if n == target_node and s != self.id:
                temp_cpu += params['s_demands']['cpu'][s]
                temp_mem += params['s_demands']['mem'][s]
        
        temp_cpu += self.cpu
        temp_mem += self.mem
        
        cpu_violation = max(0, temp_cpu - params['caps']['cpu'][target_node])
        mem_violation = max(0, temp_mem - params['caps']['mem'][target_node])
        violation_penalty = (cpu_violation + mem_violation) * self.w_violation
        
        # 3. 價格成本（使用 config 權重）
        price_cost = prices[target_node] * (self.cpu + self.mem) * self.w_price
        
        # 4. 負載平衡獎勵（使用 config 參數）
        util_c = temp_cpu / params['caps']['cpu'][target_node] if params['caps']['cpu'][target_node] > 0 else 1
        util_m = temp_mem / params['caps']['mem'][target_node] if params['caps']['mem'][target_node] > 0 else 1
        util = max(util_c, util_m)
        
        # 計算全局負載標準差
        all_utils = []
        for n in range(params['n_nodes']):
            node_cpu = params['bg_load']['cpu'][n]
            node_mem = params['bg_load']['mem'][n]
            for s, sn in enumerate(assignment):
                if sn == n:
                    node_cpu += params['s_demands']['cpu'][s]
                    node_mem += params['s_demands']['mem'][s]
            u_c = node_cpu / params['caps']['cpu'][n] if params['caps']['cpu'][n] > 0 else 1
            u_m = node_mem / params['caps']['mem'][n] if params['caps']['mem'][n] > 0 else 1
            all_utils.append(max(u_c, u_m))
        
        util_std = np.std(all_utils)
        balance_penalty = util_std * self.w_balance
        
        # 利用率獎勵（使用 config 參數）
        balance_bonus = 0
        if self.bonus_range[0] < util < self.bonus_range[1]:
            balance_bonus = self.bonus_value  # 負數表示獎勵
        elif util > 0.9:
            balance_bonus = self.bonus_penalty  # 正數表示懲罰
        
        # 最終效用
        utility = -(comm_cost * self.w_comm + violation_penalty + price_cost + balance_penalty) + balance_bonus
        return utility

    def step_replicator(self, prices, lat_mat, interactions, assignment, params, temp, iteration):
        """Replicator Dynamics: 向高效用節點遷移"""
        
        # 自適應探索策略
        if iteration < 20:
            candidates = list(range(self.n_nodes))
        elif iteration < 50:
            neighbors = [self.node_idx]
            for i in range(self.n_nodes):
                if lat_mat[self.node_idx, i] < 30:
                    neighbors.append(i)
            candidates = list(set(neighbors + random.sample(range(self.n_nodes), min(3, self.n_nodes))))
        else:
            if len(self.utility_history) > 0:
                sorted_nodes = sorted(self.utility_history.items(), key=lambda x: x[1], reverse=True)
                candidates = [n for n, _ in sorted_nodes[:5]] + [self.node_idx]
            else:
                candidates = [self.node_idx] + random.sample(range(self.n_nodes), min(2, self.n_nodes-1))
        
        # 計算效用
        utilities = {}
        for n in candidates:
            u = self.calculate_utility(n, prices, lat_mat, interactions, assignment, params)
            utilities[n] = u
            
            if n in self.utility_history:
                self.utility_history[n] = 0.7 * self.utility_history[n] + 0.3 * u
            else:
                self.utility_history[n] = u
        
        # Softmax選擇
        utils_array = np.array([utilities[n] for n in candidates])
        adaptive_temp = temp * (1 + 0.1 * np.std(utils_array))
        utils_normalized = (utils_array - np.max(utils_array)) / adaptive_temp
        exp_utils = np.exp(utils_normalized)
        probs = exp_utils / np.sum(exp_utils)
        
        # ε-greedy
        epsilon = max(0.05, 0.3 * (1 - iteration / 100))
        if random.random() < epsilon:
            choice = random.choice(candidates)
        else:
            choice = np.random.choice(candidates, p=probs)
        
        # Metropolis準則
        if choice != self.node_idx:
            current_util = utilities[self.node_idx]
            new_util = utilities[choice]
            
            if new_util > current_util or random.random() < np.exp((new_util - current_util) / temp):
                self.node_idx = choice
                self.last_utility = new_util
                return True
        
        return False

# ---------------------------------------------------------
# 4. Stackelberg Game Engine
# ---------------------------------------------------------
def run_stackelberg_game(params, cfg, initial_assignment):
    n_nodes = params['n_nodes']
    n_svc = params['n_services']
    
    leaders = [ImprovedNodeLeader(
        i, params['caps']['cpu'][i], params['caps']['mem'][i], 
        params['bg_load']['cpu'][i], params['bg_load']['mem'][i], 
        cfg.lr_leader, cfg.target_util, cfg.barrier_thresholds  # 傳入 config 參數
    ) for i in range(n_nodes)]
    
    followers = [ImprovedServiceFollower(
        i, params['s_demands']['cpu'][i], params['s_demands']['mem'][i], 
        n_nodes, initial_assignment[i], cfg  # 傳入 config
    ) for i in range(n_svc)]
    
    current_temp = cfg.temperature
    best_assignment = initial_assignment.copy()
    best_cost = float('inf')
    convergence_window = deque(maxlen=cfg.conv_window)  # 使用 config 參數
    
    for it in range(cfg.max_iter):
        assign_snap = [f.node_idx for f in followers]
        
        # Leader Update
        loads_c, loads_m = np.zeros(n_nodes), np.zeros(n_nodes)
        for f in followers:
            loads_c[f.node_idx] += f.cpu
            loads_m[f.node_idx] += f.mem
        
        prices = []
        for l in leaders:
            l.update_load(loads_c[l.id], loads_m[l.id])
            l.update_price_rl()
            prices.append(l.price)
        
        # Follower Update
        moves = 0
        indices = list(range(n_svc))
        random.shuffle(indices)
        
        for i in indices:
            if followers[i].step_replicator(prices, params['lat_mat'], params['interactions'], 
                                           assign_snap, params, current_temp, it):
                moves += 1
                assign_snap[i] = followers[i].node_idx
        
        # 評估
        current_cost, cv, _, _ = evaluate_full(assign_snap, params)
        
        if current_cost < best_cost:
            best_cost = current_cost
            best_assignment = assign_snap.copy()
        
        # 收斂檢測（使用 config 參數）
        convergence_window.append(moves)
        if it > 20 and sum(convergence_window) < cfg.conv_threshold:
            print(f"  [Stackelberg] Converged at iteration {it}")
            break
        
        # 降溫（使用 config 參數）
        if it < 30:
            current_temp = max(1.0, current_temp * 0.98)
        else:
            current_temp = max(0.5, current_temp * cfg.temp_decay)
        
        if it % 20 == 0:
            print(f"  [Stackelberg] Iter {it}: Moves={moves}, Cost={current_cost:.0f}")
    
    return best_assignment

# ---------------------------------------------------------
# 5. Evaluation Functions
# ---------------------------------------------------------
def evaluate_full(assignment, params):
    """計算完整成本：通訊成本 + 超載懲罰"""
    cur_c = params['bg_load']['cpu'].copy()
    cur_m = params['bg_load']['mem'].copy()
    for s, n in enumerate(assignment):
        cur_c[n] += params['s_demands']['cpu'][s]
        cur_m[n] += params['s_demands']['mem'][s]
    
    # 超載懲罰
    cv = np.sum(np.maximum(0, cur_c - params['caps']['cpu'])) + \
         np.sum(np.maximum(0, cur_m - params['caps']['mem']))
    
    # 通訊成本
    cost = 0
    for inter in params['interactions']:
        n1, n2 = assignment[inter['s1']], assignment[inter['s2']]
        if n1 != n2: 
            cost += inter['cost'] * params['lat_mat'][n1, n2]
    
    # 負載標準差
    caps_cpu = np.where(params['caps']['cpu']==0, 1, params['caps']['cpu'])
    caps_mem = np.where(params['caps']['mem']==0, 1, params['caps']['mem'])
    
    cpu_std = np.std(cur_c / caps_cpu)
    mem_std = np.std(cur_m / caps_mem)
    
    total_cost = cost + cv * 6000
    return total_cost, cv, cpu_std, mem_std

# ---------------------------------------------------------
# 6. Main Comparison
# ---------------------------------------------------------
def run_three_way_comparison(cfg):
    svc_df, s_demands, interactions = load_services()
    moma_results = load_moma_results()
    
    if moma_results is None:
        print("ERROR: Please run phase3_moma.py first to generate MOMA results!")
        return None
    
    results = []
    
    for t in range(0, 100, 5):
        try:
            print(f"\n{'='*60}")
            print(f"Processing Time Window T={t}")
            print('='*60)
            
            random.seed(cfg.seed + t)
            np.random.seed(cfg.seed + t)
            
            # 載入環境
            nodes, lat, node_map = load_environment(t, 5)
            n_nodes = len(nodes)
            caps = {'cpu': [], 'mem': []}
            bg = {'cpu': [], 'mem': []}
            
            for n in nodes:
                spec = cfg.dev_specs[n['device_type']]
                caps['cpu'].append(spec['cpu_cores'])
                caps['mem'].append(spec['memory_gb'])
                bg['cpu'].append(spec['cpu_cores'] * n['cpu_percent']/100)
                bg['mem'].append(n['memory_gb'])
            
            for k in caps: caps[k] = np.array(caps[k])
            for k in bg: bg[k] = np.array(bg[k])
            
            params = {
                'n_nodes': n_nodes, 
                'n_services': len(svc_df), 
                'lat_mat': lat, 
                's_demands': s_demands, 
                'caps': caps, 
                'bg_load': bg, 
                'interactions': interactions
            }
            
            # 1. Greedy
            print("\n[1/3] Running Greedy...")
            greedy_assign = generate_greedy(len(svc_df), n_nodes, caps, bg['cpu'], bg['mem'], s_demands)
            g_cost, g_cv, g_cpu, g_mem = evaluate_full(greedy_assign, params)
            print(f"      Cost: {g_cost:.0f}, CV: {g_cv:.2f}")
            
            # 2. MOMA (從檔案讀取)
            print("[2/3] Loading MOMA results from file...")
            moma_row = moma_results[moma_results['time'] == t]
            if moma_row.empty:
                print(f"      WARNING: No MOMA data for T={t}")
                continue
            
            m_cost = moma_row.iloc[0]['moma_comm']
            m_cpu = moma_row.iloc[0]['moma_cpu_std']
            m_mem = moma_row.iloc[0]['moma_mem_std']
            print(f"      Cost: {m_cost:.0f} (from saved results)")
            
            # 3. Stackelberg Game
            print("[3/3] Running Stackelberg Game...")
            gt_assign = run_stackelberg_game(params, cfg, greedy_assign)
            gt_cost, gt_cv, gt_cpu, gt_mem = evaluate_full(gt_assign, params)
            print(f"      Cost: {gt_cost:.0f}, CV: {gt_cv:.2f}")
            
            # 計算改進幅度
            greedy_vs_moma = ((g_cost - m_cost) / g_cost * 100) if g_cost > 0 else 0
            greedy_vs_stack = ((g_cost - gt_cost) / g_cost * 100) if g_cost > 0 else 0
            moma_vs_stack = ((m_cost - gt_cost) / m_cost * 100) if m_cost > 0 else 0
            
            print(f"\n{'='*60}")
            print("PERFORMANCE SUMMARY:")
            print(f"  Greedy:      {g_cost:.0f}")
            print(f"  MOMA:        {m_cost:.0f} ({greedy_vs_moma:+.1f}% vs Greedy)")
            print(f"  Stackelberg: {gt_cost:.0f} ({greedy_vs_stack:+.1f}% vs Greedy, {moma_vs_stack:+.1f}% vs MOMA)")
            print('='*60)
            
            results.append({
                'time': t,
                'greedy_comm': g_cost,
                'greedy_cpu_std': g_cpu,
                'greedy_mem_std': g_mem,
                'moma_comm': m_cost,
                'moma_cpu_std': m_cpu,
                'moma_mem_std': m_mem,
                'stackelberg_comm': gt_cost,
                'stackelberg_cpu_std': gt_cpu,
                'stackelberg_mem_std': gt_mem,
                'improvement_moma_vs_greedy': greedy_vs_moma,
                'improvement_stack_vs_greedy': greedy_vs_stack,
                'improvement_stack_vs_moma': moma_vs_stack
            })
            
        except Exception as e:
            print(f"Error at T={t}: {e}")
            import traceback
            traceback.print_exc()
            break
    
    return pd.DataFrame(results)

# ---------------------------------------------------------
# 7. MOMA-Style Visualization (三張獨立圖表)
# ---------------------------------------------------------
def plot_moma_style_comparison(df):
    """按照 MOMA 的風格繪製三張獨立圖表"""
    
    # 統一風格設定 (參考 MOMA)
    greedy_style = {'color': '#4682B4', 'marker': 'v', 'linestyle': '--', 
                    'label': 'Greedy', 'alpha': 0.7, 'linewidth': 2, 'markersize': 6}
    moma_style = {'color': '#DC143C', 'marker': 'o', 'linestyle': '-', 
                  'label': 'MOMA', 'linewidth': 2, 'markersize': 6}
    stack_style = {'color': '#2E8B57', 'marker': 's', 'linestyle': '-', 
                   'label': 'Stackelberg Game', 'linewidth': 2, 'markersize': 6}
    
    # ==================== 圖 1: CPU Balance ====================
    plt.figure(figsize=(10, 6))
    plt.plot(df['time'], df['greedy_cpu_std'], **greedy_style)
    plt.plot(df['time'], df['moma_cpu_std'], **moma_style)
    plt.plot(df['time'], df['stackelberg_cpu_std'], **stack_style)
    plt.title('(a) Computing Resource Balance Comparison')
    plt.xlabel('Time Window')
    plt.ylabel('Std Dev in CPU Utilization')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("phase3_comparison_cpu.png")
    print("✓ Saved: phase3_comparison_cpu.png")
    plt.close()
    
    # ==================== 圖 2: Memory Balance ====================
    plt.figure(figsize=(10, 6))
    plt.plot(df['time'], df['greedy_mem_std'], **greedy_style)
    plt.plot(df['time'], df['moma_mem_std'], **moma_style)
    plt.plot(df['time'], df['stackelberg_mem_std'], **stack_style)
    plt.title('(b) Memory Resource Balance Comparison')
    plt.xlabel('Time Window')
    plt.ylabel('Std Dev in Memory Utilization')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("phase3_comparison_mem.png")
    print("✓ Saved: phase3_comparison_mem.png")
    plt.close()
    
    # ==================== 圖 3: Communication Cost ====================
    plt.figure(figsize=(10, 6))
    plt.plot(df['time'], df['greedy_comm'], **greedy_style)
    plt.plot(df['time'], df['moma_comm'], **moma_style)
    plt.plot(df['time'], df['stackelberg_comm'], **stack_style)
    plt.title('(c) Communication Cost Comparison')
    plt.xlabel('Time Window')
    plt.ylabel(r'Total Cost $\sum (Bandwidth Cost_{i,j} \times Latency_{node(i), node(j)})$')

# ---------------------------------------------------------
# Main Entry
# ---------------------------------------------------------
if __name__ == "__main__":
    parser = optparse.OptionParser()
    parser.add_option("-i", "--input", dest="input", default="device_spec.cfg")
    (opts, args) = parser.parse_args()
    
    print("="*70)
    print("STACKELBERG GAME OPTIMIZATION FOR MICROSERVICE ALLOCATION")
    print("="*70)
    
    cfg = GameConfig(opts.input)
    df = run_three_way_comparison(cfg)
    
    if df is not None and not df.empty:
        df.to_csv("phase3_three_way_results.csv", index=False)
        print("\n✓ Results saved: phase3_three_way_results.csv")
        
        print("\n" + "="*70)
        print("FINAL PERFORMANCE SUMMARY (All Time Windows)")
        print("="*70)
        print(f"{'Metric':<40} {'Greedy':<12} {'MOMA':<12} {'Stackelberg':<12}")
        print("-"*70)
        
        # Communication Cost
        print(f"{'Average Total Cost':<40} {df['greedy_comm'].mean():<12.1f} "
              f"{df['moma_comm'].mean():<12.1f} {df['stackelberg_comm'].mean():<12.1f}")
        
        # CPU Balance
        print(f"{'Average CPU Std Dev':<40} {df['greedy_cpu_std'].mean():<12.4f} "
              f"{df['moma_cpu_std'].mean():<12.4f} {df['stackelberg_cpu_std'].mean():<12.4f}")
        
        # Memory Balance
        print(f"{'Average Memory Std Dev':<40} {df['greedy_mem_std'].mean():<12.4f} "
              f"{df['moma_mem_std'].mean():<12.4f} {df['stackelberg_mem_std'].mean():<12.4f}")
        
        print("-"*70)
        
        # Improvement Statistics
        print(f"\n{'IMPROVEMENT vs GREEDY (%)':<40}")
        print(f"{'  MOMA Average':<40} {df['improvement_moma_vs_greedy'].mean():>12.2f}%")
        print(f"{'  Stackelberg Average':<40} {df['improvement_stack_vs_greedy'].mean():>12.2f}%")
        print(f"\n{'IMPROVEMENT vs MOMA (%)':<40}")
        print(f"{'  Stackelberg Average':<40} {df['improvement_stack_vs_moma'].mean():>12.2f}%")
        
        print("-"*70)
        
        # Win Rate
        stack_wins_greedy = (df['stackelberg_comm'] < df['greedy_comm']).sum()
        stack_wins_moma = (df['stackelberg_comm'] < df['moma_comm']).sum()
        total_windows = len(df)
        
        print(f"\n{'WIN RATE (Lower Cost Wins)':<40}")
        print(f"{'  Stackelberg vs Greedy':<40} {stack_wins_greedy}/{total_windows} "
              f"({stack_wins_greedy/total_windows*100:.1f}%)")
        print(f"{'  Stackelberg vs MOMA':<40} {stack_wins_moma}/{total_windows} "
              f"({stack_wins_moma/total_windows*100:.1f}%)")
        
        print("="*70)
        
        # Generate Plots
        print("\nGenerating comparison plots...")
        plot_moma_style_comparison(df)
        
        print("\n" + "="*70)
        print("PARAMETER TUNING GUIDE")
        print("="*70)
        print("""
To adjust performance, modify these parameters in your .cfg file:

[GameTheory Section]
1. maxIterations (Current: 150)
   - Range: 100-300
   - Higher = More convergence but slower
   - Recommended: 150-200 for balance
   
2. leaderLearningRate (Current: 0.1)
   - Range: 0.05-0.3
   - Lower = Stable pricing, slower adaptation
   - Higher = Fast response, may oscillate
   - Recommended: 0.08-0.15
   
3. temperature (Current: 12.0)
   - Range: 5.0-20.0
   - Higher = More exploration (avoid local optimum)
   - Lower = More exploitation (converge faster)
   - Recommended: 10.0-15.0

[In-Code Tuning Options]
Edit the following constants in ImprovedServiceFollower.calculate_utility():

4. violation_penalty multiplier (Current: 8000)
   - Range: 5000-15000
   - Higher = Stronger constraint enforcement
   - Use 10000+ if seeing capacity violations
   
5. balance_penalty multiplier (Current: 500)
   - Range: 300-1000
   - Higher = More uniform load distribution
   - Increase if CPU/Mem Std too high
   
6. balance_bonus values (Current: -200/+300)
   - Adjust to shift target utilization range
   - More negative bonus = encourage that utilization
   
7. comm_cost weight (Current: 0.3)
   - Range: 0.1-1.0
   - Lower = Prioritize load balance over communication
   - Higher = Prioritize communication efficiency
   
8. target_util in Leader (Current: 0.6)
   - Range: 0.5-0.8
   - Lower = More conservative resource usage
   - Higher = Allow tighter packing

QUICK TUNING RECIPES:
- Need better load balance? Increase balance_penalty (500→800)
- Too many violations? Increase violation_penalty (8000→12000)
- Converging too slowly? Increase maxIterations (150→200)
- Solution unstable? Decrease leaderLearningRate (0.1→0.08)
        """)
    print("="*70)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("phase3_comparison_cost.png")
    print("✓ Saved: phase3_comparison_cost.png")
    plt.close()

# ---------------------------------------------------------
# Main Entry
# ---------------------------------------------------------
if __name__ == "__main__":
    parser = optparse.OptionParser()
    parser.add_option("-i", "--input", dest="input", default="device_spec.cfg")
    (opts, args) = parser.parse_args()
    
    cfg = GameConfig(opts.input)
    df = run_three_way_comparison(cfg)
    
    if df is not None and not df.empty:
        df.to_csv("phase3_three_way_results.csv", index=False)
        
        print("\n" + "="*70)
        print("FINAL PERFORMANCE SUMMARY (All Time Windows)")
        print("="*70)
        print(f"{'Metric':<40} {'Greedy':<12} {'MOMA':<12} {'Stackelberg':<12}")
        print("-"*70)
        print(f"{'Average Total Cost':<40} {df['greedy_comm'].mean():<12.1f} "
              f"{df['moma_comm'].mean():<12.1f} {df['stackelberg_comm'].mean():<12.1f}")
        print(f"{'Average CPU Std Dev':<40} {df['greedy_cpu_std'].mean():<12.3f} "
                f"{df['moma_cpu_std'].mean():<12.3f} {df['stackelberg_cpu_std'].mean():<12.3f}")
    
    print("="*70)
    print("Stackelberg Model Run Time Costs: %s seconds" % (time.time() - start_time))