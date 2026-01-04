#
# Individual_moma.py
# Multi-objective Individual for NSGA-II with parallel fitness evaluation
#

import numpy as np

class Individual:
    """
    Individual for Multi-Objective Microservice Assignment
    Chromosome: array of node assignments for each service
    """
    uniprng = None
    normprng = None
    evaluator = None  # ClusterEvaluator instance
    num_services = None
    num_nodes = None
    
    def __init__(self, chromosome=None):
        """Initialize individual with random or given chromosome"""
        if chromosome is None:
            # Random initialization
            self.chromosome = np.random.randint(0, self.num_nodes, self.num_services)
        else:
            self.chromosome = np.array(chromosome, dtype=int)
        
        # Fitness values (to be evaluated)
        self.objectives = None  # [comm_cost, balance_score]
        self.constraint_violation = None
        
        # NSGA-II metrics
        self.rank = None
        self.crowding_distance = 0.0
        self.domination_count = 0
        self.dominated_solutions = []
    
    def evaluate(self):
        """Evaluate fitness using the evaluator"""
        comm, bal, cv, _ = self.evaluator.evaluate_assignment(self.chromosome)
        self.objectives = np.array([comm, bal])
        self.constraint_violation = cv
    
    def dominates(self, other):
        """Check if this individual dominates another (Pareto dominance)"""
        # Handle constraint violations first
        if self.constraint_violation > 0 and other.constraint_violation > 0:
            return self.constraint_violation < other.constraint_violation
        elif self.constraint_violation > 0:
            return False
        elif other.constraint_violation > 0:
            return True
        
        # Standard Pareto dominance (minimize both objectives)
        better_in_any = False
        for i in range(len(self.objectives)):
            if self.objectives[i] > other.objectives[i]:
                return False
            elif self.objectives[i] < other.objectives[i]:
                better_in_any = True
        
        return better_in_any
    
    def crossover(self, other):
        """Two-point crossover for assignment chromosome"""
        if self.num_services <= 2:
            # Too short for two-point, use single point
            point = self.uniprng.randint(1, self.num_services)
            child1_chr = np.concatenate([self.chromosome[:point], other.chromosome[point:]])
            child2_chr = np.concatenate([other.chromosome[:point], self.chromosome[point:]])
        else:
            # Two-point crossover
            point1 = self.uniprng.randint(1, self.num_services - 1)
            point2 = self.uniprng.randint(point1 + 1, self.num_services)
            
            child1_chr = np.concatenate([
                self.chromosome[:point1],
                other.chromosome[point1:point2],
                self.chromosome[point2:]
            ])
            child2_chr = np.concatenate([
                other.chromosome[:point1],
                self.chromosome[point1:point2],
                other.chromosome[point2:]
            ])
        
        child1 = Individual(child1_chr)
        child2 = Individual(child2_chr)
        
        return child1, child2
    
    def mutate(self, mutation_prob=0.1):
        """Swap mutation: randomly change node assignments"""
        for i in range(self.num_services):
            if self.uniprng.random() < mutation_prob:
                # Randomly assign to a different node
                self.chromosome[i] = self.uniprng.randint(0, self.num_nodes)
        
        # Reset fitness after mutation
        self.objectives = None
        self.constraint_violation = None
    
    def copy(self):
        """Create a deep copy of this individual"""
        new_ind = Individual(self.chromosome.copy())
        if self.objectives is not None:
            new_ind.objectives = self.objectives.copy()
        new_ind.constraint_violation = self.constraint_violation
        new_ind.rank = self.rank
        new_ind.crowding_distance = self.crowding_distance
        return new_ind
    
    def __str__(self):
        if self.objectives is not None:
            return f"Rank: {self.rank}, CD: {self.crowding_distance:.4f}, " \
                   f"Obj: [{self.objectives[0]:.2f}, {self.objectives[1]:.4f}], CV: {self.constraint_violation:.2f}"
        else:
            return f"Unevaluated individual"


class Worker:
    """Worker class for parallel fitness evaluation"""
    
    @staticmethod
    def evaluate_individual(chromosome):
        """
        Static method for parallel evaluation
        Returns: (objectives, constraint_violation)
        """
        comm, bal, cv, _ = Individual.evaluator.evaluate_assignment(chromosome)
        return np.array([comm, bal]), cv