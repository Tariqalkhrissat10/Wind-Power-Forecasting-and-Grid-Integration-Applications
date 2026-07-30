# -*- coding: utf-8 -*-
"""
Created on Tue Apr  7 13:41:57 2026

@author: apple pc
"""

import numpy as np

# ===================== Objective Functions =====================
def sphere(x):
    return np.sum(x**2)


# ===================== Stochastic Paint Optimizer =====================
class StochasticPaintOptimizer:
    def __init__(
        self,
        obj_func,
        dim,
        lb,
        ub,
        population_size=30,
        max_iter=500,
        paint_strength=0.2,
        decay=0.98,
        verbose=False,
    ):
        """
        obj_func: تابع هدف
        dim: ابعاد مسأله
        lb: حد پایین (list یا scalar)
        ub: حد بالا (list یا scalar)
        population_size: تعداد ذرات
        max_iter: تعداد تکرار
        paint_strength: میزان "رنگ" یا exploration
        decay: نرخ کاهش paint_strength
        """
        self.obj_func = obj_func
        self.dim = dim
        self.lb = np.ones(dim) * lb if np.isscalar(lb) else np.array(lb)
        self.ub = np.ones(dim) * ub if np.isscalar(ub) else np.array(ub)
        self.pop_size = population_size
        self.max_iter = max_iter
        self.paint_strength = paint_strength
        self.decay = decay

        # initialize population
        self.pop = np.random.uniform(self.lb, self.ub, (self.pop_size, self.dim))
        self.fitness = np.apply_along_axis(self.obj_func, 1, self.pop)

        # store best
        self.best_idx = np.argmin(self.fitness)
        self.best_pos = self.pop[self.best_idx].copy()
        self.best_fit = self.fitness[self.best_idx]

    def optimize(self):
        for it in range(self.max_iter):
            for i in range(self.pop_size):
                # ===================== Paint (exploration) =====================
                r = np.random.uniform(-1, 1, self.dim)
                direction = r * self.paint_strength

                candidate = self.pop[i] + direction
                candidate = np.clip(candidate, self.lb, self.ub)

                candidate_fit = self.obj_func(candidate)

                # update particle
                if candidate_fit < self.fitness[i]:
                    self.pop[i] = candidate
                    self.fitness[i] = candidate_fit

                # global best update
                if candidate_fit < self.best_fit:
                    self.best_pos = candidate.copy()
                    self.best_fit = candidate_fit

            # decay paint strength
            self.paint_strength *= self.decay

            if it % 50 == 0:
                print(
                    f"Iter {it} — Best Fit: {self.best_fit:.6f}, Paint: {self.paint_strength:.5f}"
                )

        return self.best_pos, self.best_fit