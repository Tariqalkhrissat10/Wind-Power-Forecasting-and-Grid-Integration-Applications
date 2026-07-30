# -*- coding: utf-8 -*-
"""
Created on Tue Apr  7 13:43:22 2026

@author: apple pc
"""

import numpy as np

# ===================== تابع هدف نمونه =====================
def sphere(x):
    return np.sum(x**2)


# ===================== Cuckoo Search =====================
class CuckooSearch:
    def __init__(
        self,
        obj_func,
        dim,
        lb,
        ub,
        n_nests=25,
        pa=0.25,
        max_iter=500,
        alpha=0.01,
        verbose=False,
    ):
        """
        obj_func: تابع هدف
        dim: ابعاد مسأله
        lb: حد پایین (list یا scalar)
        ub: حد بالا (list یا scalar)
        n_nests: تعداد لانه‌ها
        pa: احتمال از بین رفتن تخم‌ها
        max_iter: تعداد تکرار
        alpha: مقیاس Levy flight
        """
        self.obj_func = obj_func
        self.dim = dim
        self.lb = np.ones(dim) * lb if np.isscalar(lb) else np.array(lb)
        self.ub = np.ones(dim) * ub if np.isscalar(ub) else np.array(ub)
        self.n_nests = n_nests
        self.pa = pa
        self.max_iter = max_iter
        self.alpha = alpha
        self.verbose = verbose

        # initialize nests
        self.nests = np.random.uniform(self.lb, self.ub, (n_nests, dim))
        self.fitness = np.apply_along_axis(self.obj_func, 1, self.nests)

        # global best
        self.best_idx = np.argmin(self.fitness)
        self.best_pos = self.nests[self.best_idx].copy()
        self.best_fit = self.fitness[self.best_idx]

    # ===================== Levy flight =====================
    def levy_flight(self, lam=1.5):
        sigma_u = (np.math.gamma(1 + lam) * np.sin(np.pi * lam / 2) /
                   (np.math.gamma((1 + lam) / 2) * lam * 2 ** ((lam - 1) / 2))) ** (1 / lam)
        u = np.random.normal(0, sigma_u, self.dim)
        v = np.random.normal(0, 1, self.dim)
        step = u / np.abs(v) ** (1 / lam)
        return step

    # ===================== Optimize =====================
    def optimize(self):
        for it in range(self.max_iter):
            # generate new solutions by Levy flight
            for i in range(self.n_nests):
                step = self.alpha * self.levy_flight()
                new_solution = self.nests[i] + step
                new_solution = np.clip(new_solution, self.lb, self.ub)
                new_fitness = self.obj_func(new_solution)

                if new_fitness < self.fitness[i]:
                    self.nests[i] = new_solution
                    self.fitness[i] = new_fitness

                    # update global best
                    if new_fitness < self.best_fit:
                        self.best_pos = new_solution.copy()
                        self.best_fit = new_fitness

            # Abandon some nests
            for i in range(self.n_nests):
                if np.random.rand() < self.pa:
                    rand_nest = np.random.randint(self.n_nests)
                    step_size = np.random.rand(self.dim) * (self.nests[rand_nest] - self.nests[i])
                    self.nests[i] += step_size
                    self.nests[i] = np.clip(self.nests[i], self.lb, self.ub)
                    self.fitness[i] = self.obj_func(self.nests[i])

                    # update global best
                    if self.fitness[i] < self.best_fit:
                        self.best_pos = self.nests[i].copy()
                        self.best_fit = self.fitness[i]

            if self.verbose and it % 50 == 0:
                print(f"Iter {it} — Best Fit: {self.best_fit:.6f}")

        return self.best_pos, self.best_fit