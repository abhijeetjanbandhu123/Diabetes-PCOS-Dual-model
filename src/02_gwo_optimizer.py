import numpy as np

class GreyWolfOptimizer:
    """
    Grey Wolf Optimizer (GWO) algorithm for hyperparameter tuning.
    Mimics the leadership hierarchy and hunting mechanism of grey wolves in nature.
    Alpha, Beta, and Delta are the fittest solutions.
    """
    def __init__(self, obj_func, bounds, num_wolves=10, max_iter=20, maximize=True):
        """
        :param obj_func: The objective function to optimize (takes a list/array of params, returns score)
        :param bounds: List of tuples [(min, max), (min, max)...] for each dimension
        :param num_wolves: Number of wolves in the pack
        :param max_iter: Maximum number of iterations
        :param maximize: If True, maximizes the objective function (e.g. Accuracy/F1). If False, minimizes (e.g. Loss)
        """
        self.obj_func = obj_func
        self.bounds = np.array(bounds)
        self.num_wolves = num_wolves
        self.max_iter = max_iter
        self.dim = len(bounds)
        self.maximize = maximize
        
        # Initialize Alpha, Beta, and Delta wolves
        inf = float('-inf') if maximize else float('inf')
        self.alpha_score = inf
        self.alpha_pos = np.zeros(self.dim)
        
        self.beta_score = inf
        self.beta_pos = np.zeros(self.dim)
        
        self.delta_score = inf
        self.delta_pos = np.zeros(self.dim)
        
        # Initialize wolf positions randomly within bounds
        self.wolves = np.random.uniform(self.bounds[:, 0], self.bounds[:, 1], (self.num_wolves, self.dim))

    def _update_leaders(self, pos, score):
        # Update Alpha, Beta, and Delta based on fitness
        if self.maximize:
            if score > self.alpha_score:
                self.delta_score = self.beta_score
                self.delta_pos = self.beta_pos.copy()
                self.beta_score = self.alpha_score
                self.beta_pos = self.alpha_pos.copy()
                self.alpha_score = score
                self.alpha_pos = pos.copy()
            elif score > self.beta_score:
                self.delta_score = self.beta_score
                self.delta_pos = self.beta_pos.copy()
                self.beta_score = score
                self.beta_pos = pos.copy()
            elif score > self.delta_score:
                self.delta_score = score
                self.delta_pos = pos.copy()
        else:
            if score < self.alpha_score:
                self.delta_score = self.beta_score
                self.delta_pos = self.beta_pos.copy()
                self.beta_score = self.alpha_score
                self.beta_pos = self.alpha_pos.copy()
                self.alpha_score = score
                self.alpha_pos = pos.copy()
            elif score < self.beta_score:
                self.delta_score = self.beta_score
                self.delta_pos = self.beta_pos.copy()
                self.beta_score = score
                self.beta_pos = pos.copy()
            elif score < self.delta_score:
                self.delta_score = score
                self.delta_pos = pos.copy()

    def optimize(self):
        print(f"Starting Grey Wolf Optimization ({self.max_iter} Iterations, {self.num_wolves} Wolves)")
        for t in range(self.max_iter):
            # Calculate fitness for all wolves
            for i in range(self.num_wolves):
                # Ensure wolves are within bounds
                self.wolves[i] = np.clip(self.wolves[i], self.bounds[:, 0], self.bounds[:, 1])
                
                # Evaluate fitness
                fitness = self.obj_func(self.wolves[i])
                
                # Update Alpha, Beta, Delta
                self._update_leaders(self.wolves[i], fitness)
                
            # a decreases linearly from 2 to 0
            a = 2 - t * (2 / self.max_iter)
            
            # Update position of all wolves
            for i in range(self.num_wolves):
                for j in range(self.dim):
                    # Alpha wolf influence
                    r1, r2 = np.random.rand(), np.random.rand()
                    A1 = 2 * a * r1 - a
                    C1 = 2 * r2
                    D_alpha = abs(C1 * self.alpha_pos[j] - self.wolves[i, j])
                    X1 = self.alpha_pos[j] - A1 * D_alpha
                    
                    # Beta wolf influence
                    r1, r2 = np.random.rand(), np.random.rand()
                    A2 = 2 * a * r1 - a
                    C2 = 2 * r2
                    D_beta = abs(C2 * self.beta_pos[j] - self.wolves[i, j])
                    X2 = self.beta_pos[j] - A2 * D_beta
                    
                    # Delta wolf influence
                    r1, r2 = np.random.rand(), np.random.rand()
                    A3 = 2 * a * r1 - a
                    C3 = 2 * r2
                    D_delta = abs(C3 * self.delta_pos[j] - self.wolves[i, j])
                    X3 = self.delta_pos[j] - A3 * D_delta
                    
                    # New position is average of the three leaders' influence
                    self.wolves[i, j] = (X1 + X2 + X3) / 3.0
            
            print(f"GWO Iteration {t+1}/{self.max_iter} | Best Score (Alpha): {self.alpha_score:.4f}")
            
        print("Optimization Complete.")
        print(f"Best Hyperparameters Found: {self.alpha_pos}")
        print(f"Highest Score Achieved: {self.alpha_score:.4f}")
        return self.alpha_pos, self.alpha_score
