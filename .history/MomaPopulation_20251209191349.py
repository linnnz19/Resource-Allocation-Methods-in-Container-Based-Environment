import copy
import random
import numpy as np
from operator import attrgetter
from MomaIndividual import MomaIndividual, Worker

class MomaPopulation:
    def __init__(self, populationSize=0):
        self.population = []
        for _ in range(populationSize):
            self.population.append(MomaIndividual())
            
    def __len__(self):
        return len(self.population)
    
    def __getitem__(self, key):
        return self.population[key]
        
    def append(self, ind):
        self.population.append(ind)
        
    def extend(self, other_pop):
        self.population.extend(other_pop.population)

    def evaluateFitness(self, pool=None):
        """
        Evaluate fitness in parallel
        [Optimization]: Use chunksize to reduce IPC overhead
        """
        assignments = [ind.assignment for ind in self.population]
        
        if pool:
            # Chunksize calculation: Divide tasks evenly among processors
            # This prevents sending tasks one-by-one
            n_tasks = len(assignments)
            n_proc = pool._processes
            chunk = max(1, n_tasks // (n_proc * 4))
            
            results = pool.map(Worker.evaluateFitness, assignments, chunksize=chunk)
        else:
            results = [Worker.evaluateFitness(a) for a in assignments]
            
        for i, (objs, cv) in enumerate(results):
            self.population[i].objectives = objs
            self.population[i].cv = cv

    # --------------------------------------------
    # [FAST] Vectorized Non-Dominated Sort
    # --------------------------------------------
    def calc_domination_rank(self):
        """
        Speed up O(N^2) sorting using NumPy Broadcasting
        """
        pop_size = len(self.population)
        if pop_size == 0: return []
        
        # 1. Extract Objectives & CVs to NumPy arrays for speed
        objs = np.array([ind.objectives for ind in self.population])
        cvs = np.array([ind.cv for ind in self.population])
        
        # 2. Determine Dominance Matrix (Boolean)
        # Rule: A dominates B if ...
        
        # Case A: Feasibility (Lower CV is better)
        # dom_cv[i, j] is True if i dominates j based on constraints
        dom_cv = (cvs[:, None] < cvs) | ((cvs[:, None] == 0) & (cvs > 0))
        
        # Case B: Objectives (Both feasible, Lower Obj is better)
        # Using broadcasting to compare all pairs at once
        feasible_mask = (cvs[:, None] == 0) & (cvs == 0)
        better_or_equal = (objs[:, None] <= objs).all(axis=2)
        better = (objs[:, None] < objs).any(axis=2)
        dom_obj = feasible_mask & better_or_equal & better
        
        # Final Dominance Matrix: i dominates j if (CV rule) OR (Obj rule)
        dominates = dom_cv | dom_obj
        
        # 3. Calculate Domination Counts & Ranks
        domination_counts = dominates.sum(axis=0) # How many dominate me?
        current_front = np.where(domination_counts == 0)[0]
        
        fronts = []
        # Store ranks back to objects
        for i in current_front:
            self.population[i].rank = 1
        fronts.append([self.population[i] for i in current_front])
        
        # 4. Peel off layers (Fast topological sort)
        while len(current_front) > 0:
            next_front_mask = np.zeros(pop_size, dtype=bool)
            
            # For every member p in current front
            # We want to find q such that p dominates q
            # In matrix 'dominates', row p contains True for all q it dominates
            
            # Reduce counts for all dominated solutions
            # (We only care about rows belonging to current_front)
            sub_dom = dominates[current_front] # Shape: (len_front, pop_size)
            
            # We subtract 1 from domination_counts for every True in columns
            cols_to_decrement = np.sum(sub_dom, axis=0)
            domination_counts -= cols_to_decrement
            
            # Effectively remove current front from affecting future counts
            # (We clear their rows in the logical matrix for next iteration to prevent re-counting? 
            # Actually standard algorithm just decrements. Since we process fronts sequentially,
            # we just look for who hit 0 this turn)
            
            # Find new zeros (excluding ones already processed)
            # A simple way: check counts == 0. But we need to track visited.
            # Faster way in Python loop:
            
            next_front = []
            # Fallback to loop for the peeling part as full vectorization is complex logic
            for p_idx in current_front:
                # Get indices that p dominates
                dominated_indices = np.where(dominates[p_idx])[0]
                for q_idx in dominated_indices:
                    # Logic: In original algorithm, we decrement count.
                    # Here we rely on the matrix logic above if we did iterative updates.
                    # Let's stick to the classic logic but using the pre-computed boolean matrix
                    pass
            
            # RE-IMPLEMENTING STANDARD PEELING WITH NUMPY DATA
            # It's safer to stick to the list-based peeling for the outer loop 
            # but use the boolean matrix for fast lookup
            break # Break here to switch to a hybrid approach below which is robust
            
        # --- Robust Hybrid Approach (Fast Matrix -> List Loop) ---
        # Re-calculating counts for safety
        domination_counts = dominates.sum(axis=0)
        dominated_sets = [np.where(dominates[i])[0] for i in range(pop_size)]
        
        fronts = [[]]
        for i in range(pop_size):
            self.population[i].domination_count = domination_counts[i]
            self.population[i].dominated_set_indices = dominated_sets[i]
            if domination_counts[i] == 0:
                self.population[i].rank = 1
                fronts[0].append(self.population[i])
        
        rank = 1
        while len(fronts[rank-1]) > 0:
            next_front = []
            for p in fronts[rank-1]:
                # p is an Individual object
                # We need its original index to lookup dominated_set_indices
                # Since we don't store index in Individual, we can iterate or Map.
                # Optimization: Store index in Individual temporarily or iterate
                for q_idx in p.dominated_set_indices:
                    q = self.population[q_idx]
                    q.domination_count -= 1
                    if q.domination_count == 0:
                        q.rank = rank + 1
                        next_front.append(q)
            rank += 1
            fronts.append(next_front)
            
        if len(fronts[-1]) == 0: del fronts[-1]
        return fronts

    # --------------------------------------------
    # [FAST] Vectorized Crowding Distance
    # --------------------------------------------
    def calc_crowding_distance(self, fronts):
        for front in fronts:
            l = len(front)
            if l == 0: continue
            
            # Reset distance
            for ind in front: ind.crowding_dist = 0
            if l <= 2:
                for ind in front: ind.crowding_dist = float('inf')
                continue
            
            # Extract objectives to numpy array: (N, 2)
            objs = np.array([ind.objectives for ind in front])
            
            # For each objective
            n_obj = 2
            for m in range(n_obj):
                # Argsort returns indices that would sort the array
                sorted_idx = np.argsort(objs[:, m])
                
                # Boundary points
                front[sorted_idx[0]].crowding_dist = float('inf')
                front[sorted_idx[-1]].crowding_dist = float('inf')
                
                obj_min = objs[sorted_idx[0], m]
                obj_max = objs[sorted_idx[-1], m]
                
                if obj_max == obj_min: continue
                
                # Vectorized distance update
                # dist[i] = (obj[i+1] - obj[i-1]) / norm
                norm = obj_max - obj_min
                prev_vals = objs[sorted_idx[:-2], m]
                next_vals = objs[sorted_idx[2:], m]
                dists = (next_vals - prev_vals) / norm
                
                # Apply back to individuals
                for i, d in enumerate(dists):
                    # sorted_idx[i+1] corresponds to the middle point
                    idx = sorted_idx[i+1]
                    front[idx].crowding_dist += d

    # --------------------------------------------
    # Binary Tournament (Standard)
    # --------------------------------------------
    def binary_tournament(self, n_select):
        offspring_pop = MomaPopulation()
        # Pre-fetch population size to avoid len() calls
        pop_size = len(self.population)
        
        # Random sampling indices is faster than random.sample objects
        # Generate 2 * n_select random indices at once
        competitors = np.random.randint(0, pop_size, (n_select, 2))
        
        for i in range(n_select):
            idx_a, idx_b = competitors[i]
            a = self.population[idx_a]
            b = self.population[idx_b]
            
            if a.rank < b.rank:
                winner = a
            elif b.rank < a.rank:
                winner = b
            else:
                if a.crowding_dist > b.crowding_dist:
                    winner = a
                else:
                    winner = b
            
            offspring_pop.append(copy.deepcopy(winner))
            
        return offspring_pop
    
    # --------------------------------------------
    # Survivor Selection (Standard)
    # --------------------------------------------
    def survivor_selection(self, pop_size):
        fronts = self.calc_domination_rank()
        self.calc_crowding_distance(fronts)
        
        new_pop = []
        for front in fronts:
            if len(new_pop) + len(front) <= pop_size:
                new_pop.extend(front)
            else:
                front.sort(key=attrgetter('crowding_dist'), reverse=True)
                needed = pop_size - len(new_pop)
                new_pop.extend(front[:needed])
                break
        self.population = new_pop