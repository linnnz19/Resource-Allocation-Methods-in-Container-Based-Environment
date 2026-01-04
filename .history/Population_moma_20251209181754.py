#
# Population_moma.py
# Population class with NSGA-II selection and parallel evaluation
#

import numpy as np
import copy
from Individual_moma import Individual, Worker

class Population:
    """
    Population for NSGA-II with parallel fitness evaluation
    """
    uniprng = None
    crossover_prob = 0.9
    mutation_prob = 0.1
    
    def __init__(self, pop_size, initial_solution=None):
        """
        Initialize population
        initial_solution: optional greedy solution for seeding
        """
        self.population = []
        
        # If greedy solution provided, add it first
        if initial_solution is not None:
            self.population.append(Individual(initial_solution))
            remaining = pop_size - 1
        else:
            remaining = pop_size
        
        # Fill rest with random individuals
        for _ in range(remaining):
            self.population.append(Individual())
    
    def __len__(self):
        return len(self.population)
    
    def __getitem__(self, key):
        return self.population[key]
    
    def __setitem__(self, key, value):
        self.population[key] = value
    
    def evaluate_fitness(self, pool=None):
        """
        Evaluate fitness for all individuals in parallel
        """
        if pool is not None:
            # Parallel evaluation
            chromosomes = [ind.chromosome for ind in self.population]
            results = pool.map(Worker.evaluate_individual, chromosomes)
            
            # Assign results back
            for i, (objectives, cv) in enumerate(results):
                self.population[i].objectives = objectives
                self.population[i].constraint_violation = cv
        else:
            # Sequential fallback
            for ind in self.population:
                ind.evaluate()
    
    def fast_non_dominated_sort(self):
        """
        Fast non-dominated sorting (NSGA-II)
        Returns list of fronts, where each front is a list of individual indices
        """
        # Reset domination info
        for ind in self.population:
            ind.domination_count = 0
            ind.dominated_solutions = []
        
        fronts = [[]]
        
        # Calculate domination
        for i, p in enumerate(self.population):
            for j, q in enumerate(self.population):
                if i == j:
                    continue
                    
                if p.dominates(q):
                    p.dominated_solutions.append(j)
                elif q.dominates(p):
                    p.domination_count += 1
            
            if p.domination_count == 0:
                p.rank = 0
                fronts[0].append(i)
        
        # Build subsequent fronts
        i = 0
        while len(fronts[i]) > 0:
            next_front = []
            for p_idx in fronts[i]:
                p = self.population[p_idx]
                for q_idx in p.dominated_solutions:
                    q = self.population[q_idx]
                    q.domination_count -= 1
                    if q.domination_count == 0:
                        q.rank = i + 1
                        next_front.append(q_idx)
            i += 1
            fronts.append(next_front)
        
        # Remove last empty front
        fronts.pop()
        
        return fronts
    
    def calculate_crowding_distance(self, front_indices):
        """
        Calculate crowding distance for individuals in a front
        """
        if len(front_indices) == 0:
            return
        
        # Reset crowding distances
        for idx in front_indices:
            self.population[idx].crowding_distance = 0.0
        
        if len(front_indices) <= 2:
            # Boundary solutions get infinite distance
            for idx in front_indices:
                self.population[idx].crowding_distance = float('inf')
            return
        
        # Calculate for each objective
        num_objectives = len(self.population[front_indices[0]].objectives)
        
        for m in range(num_objectives):
            # Sort by m-th objective
            front_indices.sort(key=lambda x: self.population[x].objectives[m])
            
            # Boundary solutions get infinite distance
            self.population[front_indices[0]].crowding_distance = float('inf')
            self.population[front_indices[-1]].crowding_distance = float('inf')
            
            # Get objective range
            obj_min = self.population[front_indices[0]].objectives[m]
            obj_max = self.population[front_indices[-1]].objectives[m]
            obj_range = obj_max - obj_min
            
            if obj_range == 0:
                continue
            
            # Calculate distances for intermediate solutions
            for i in range(1, len(front_indices) - 1):
                idx = front_indices[i]
                idx_prev = front_indices[i - 1]
                idx_next = front_indices[i + 1]
                
                distance = (self.population[idx_next].objectives[m] - 
                           self.population[idx_prev].objectives[m]) / obj_range
                
                self.population[idx].crowding_distance += distance
    
    def binary_tournament_selection(self):
        """
        Binary tournament selection based on rank and crowding distance
        Returns index of winner
        """
        idx1 = self.uniprng.randint(0, len(self.population))
        idx2 = self.uniprng.randint(0, len(self.population))
        
        # Ensure different individuals
        while idx1 == idx2:
            idx2 = self.uniprng.randint(0, len(self.population))
        
        ind1 = self.population[idx1]
        ind2 = self.population[idx2]
        
        # Compare by rank first
        if ind1.rank < ind2.rank:
            return idx1
        elif ind2.rank < ind1.rank:
            return idx2
        else:
            # Same rank, compare by crowding distance (prefer larger)
            if ind1.crowding_distance > ind2.crowding_distance:
                return idx1
            else:
                return idx2
    
    def create_offspring(self):
        """
        Create offspring population using crossover and mutation
        """
        offspring = []
        
        while len(offspring) < len(self.population):
            # Select parents
            parent1_idx = self.binary_tournament_selection()
            parent2_idx = self.binary_tournament_selection()
            
            parent1 = self.population[parent1_idx]
            parent2 = self.population[parent2_idx]
            
            # Crossover
            if self.uniprng.random() < self.crossover_prob:
                child1, child2 = parent1.crossover(parent2)
            else:
                child1 = parent1.copy()
                child2 = parent2.copy()
            
            # Mutation
            child1.mutate(self.mutation_prob)
            child2.mutate(self.mutation_prob)
            
            offspring.append(child1)
            if len(offspring) < len(self.population):
                offspring.append(child2)
        
        return offspring
    
    def environmental_selection(self, offspring, pool=None):
        """
        NSGA-II environmental selection: combine parents and offspring,
        then select best N individuals
        """
        # Evaluate offspring
        offspring_pop = Population.__new__(Population)
        offspring_pop.population = offspring
        offspring_pop.evaluate_fitness(pool)
        
        # Combine populations
        combined = self.population + offspring
        
        # Fast non-dominated sort
        temp_pop = Population.__new__(Population)
        temp_pop.population = combined
        fronts = temp_pop.fast_non_dominated_sort()
        
        # Select individuals for next generation
        new_population = []
        for front in fronts:
            if len(new_population) + len(front) <= len(self.population):
                # Add entire front
                for idx in front:
                    new_population.append(combined[idx])
            else:
                # Front doesn't fit entirely, need crowding distance sorting
                temp_pop.calculate_crowding_distance(front)
                
                # Sort by crowding distance (descending)
                front.sort(key=lambda x: combined[x].crowding_distance, reverse=True)
                
                # Fill remaining slots
                remaining = len(self.population) - len(new_population)
                for i in range(remaining):
                    new_population.append(combined[front[i]])
                break
        
        self.population = new_population
    
    def get_pareto_front(self):
        """
        Return individuals in the first Pareto front
        """
        fronts = self.fast_non_dominated_sort()
        if len(fronts) > 0:
            return [self.population[idx] for idx in fronts[0]]
        return []
    
    def __str__(self):
        s = ''
        for ind in self.population:
            s += str(ind) + '\n'
        return s