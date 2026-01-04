# MomaPopulation.py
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
        """Evaluate objectives in parallel"""
        # Extract assignments
        assignments = [ind.assignment for ind in self.population]
        
        if pool:
            results = pool.map(Worker.evaluateFitness, assignments)
        else:
            # Sequential fallback
            results = [Worker.evaluateFitness(a) for a in assignments]
            
        # Assign back
        for i, (objs, cv) in enumerate(results):
            self.population[i].objectives = objs
            self.population[i].cv = cv

    # --------------------------------------------
    # NSGA-II: Non-Dominated Sort
    # --------------------------------------------
    def calc_domination_rank(self):
        fronts = [[]]
        for p in self.population:
            p.domination_count = 0
            p.dominated_set = []
            
            for q in self.population:
                if self._dominates(p, q):
                    p.dominated_set.append(q)
                elif self._dominates(q, p):
                    p.domination_count += 1
            
            if p.domination_count == 0:
                p.rank = 1
                fronts[0].append(p)
                
        i = 0
        while len(fronts[i]) > 0:
            next_front = []
            for p in fronts[i]:
                for q in p.dominated_set:
                    q.domination_count -= 1
                    if q.domination_count == 0:
                        q.rank = i + 2
                        next_front.append(q)
            i += 1
            fronts.append(next_front)
            
        # Remove empty last front
        if len(fronts[-1]) == 0:
            del fronts[-1]
            
        return fronts

    def _dominates(self, ind1, ind2):
        """
        Constraint-Dominance Definition:
        1. If ind1 feasible and ind2 infeasible -> ind1 dominates
        2. If both infeasible -> lower CV dominates
        3. If both feasible -> standard Pareto dominance
        """
        if ind1.cv == 0 and ind2.cv > 0: return True
        if ind1.cv > 0 and ind2.cv == 0: return False
        if ind1.cv > 0 and ind2.cv > 0: return ind1.cv < ind2.cv
        
        # Both feasible: Check objectives (Minimize)
        # Dominate if all <= and at least one <
        val1 = np.array(ind1.objectives)
        val2 = np.array(ind2.objectives)
        return np.all(val1 <= val2) and np.any(val1 < val2)

    # --------------------------------------------
    # NSGA-II: Crowding Distance
    # --------------------------------------------
    def calc_crowding_distance(self, fronts):
        for front in fronts:
            if len(front) == 0: continue
            
            # Initialize distance
            for ind in front:
                ind.crowding_dist = 0
                
            # For each objective
            n_obj = len(front[0].objectives)
            for m in range(n_obj):
                # Sort by objective m
                front.sort(key=lambda x: x.objectives[m])
                
                # Boundary points get infinity
                front[0].crowding_dist = float('inf')
                front[-1].crowding_dist = float('inf')
                
                # Range of this objective
                obj_min = front[0].objectives[m]
                obj_max = front[-1].objectives[m]
                if obj_max == obj_min: continue
                
                # Add normalized distance
                for i in range(1, len(front)-1):
                    dist = (front[i+1].objectives[m] - front[i-1].objectives[m]) / (obj_max - obj_min)
                    front[i].crowding_dist += dist

    # --------------------------------------------
    # NSGA-II: Binary Tournament Selection
    # --------------------------------------------
    def binary_tournament(self, n_select):
        offspring_pop = MomaPopulation()
        
        for _ in range(n_select):
            a, b = random.sample(self.population, 2)
            
            # Tournament Criteria:
            # 1. Rank (lower is better)
            # 2. Crowding Distance (higher is better)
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
    # Survivor Selection (Elitist Replacement)
    # --------------------------------------------
    def survivor_selection(self, pop_size):
        # 1. Sort by Rank (asc), then Crowding Dist (desc)
        # We need to compute rank/crowding first on the combined population
        fronts = self.calc_domination_rank()
        self.calc_crowding_distance(fronts)
        
        new_pop = []
        for front in fronts:
            if len(new_pop) + len(front) <= pop_size:
                new_pop.extend(front)
            else:
                # Fill the rest from this front based on crowding distance
                front.sort(key=attrgetter('crowding_dist'), reverse=True)
                needed = pop_size - len(new_pop)
                new_pop.extend(front[:needed])
                break
        
        self.population = new_pop