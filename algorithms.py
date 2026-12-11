# Implements the four recommendation algorithms and their updates after each reward.

from collections import deque

import numpy as np


def _argmax(scores, rng):
    # Randomly break ties for the highest score to avoids always picking the first (which is what numpy's argmax does)
    ties = np.flatnonzero(scores == scores.max())
    return int(rng.choice(ties))


class StandardLinUCB:
    def __init__(self, dimension, rng, lambda_reg=1.0, alpha=1.0):
        self.dimension = dimension
        self.lambda_reg = lambda_reg
        self.alpha = alpha
        self.rng = rng
        self.I = np.eye(dimension)
        self.A = lambda_reg * self.I
        self.b = np.zeros(dimension)

    def theta(self):
        return np.linalg.solve(self.A, self.b)

    def predicted_rewards(self, X):
        return X @ self.theta()

    def scores(self, X):
        projected = X @ np.linalg.inv(self.A)
        variance = np.sum(projected * X, axis=1)
        return projected @ self.b + self.alpha * np.sqrt(np.maximum(variance, 0))

    def select(self, X):
        return _argmax(self.scores(X), self.rng)

    def update(self, x, reward):
        self.A += np.outer(x, x)
        self.b += reward * x


class SlidingWindowLinUCB(StandardLinUCB):
    def __init__(self, dimension, window_size, rng, lambda_reg=1.0, alpha=1.0):
        super().__init__(dimension, lambda_reg=lambda_reg, alpha=alpha, rng=rng)
        self.window_size = window_size
        self.history = deque()

    def update(self, x, reward):
        super().update(x, reward)
        self.history.append((x.copy(), reward))
        if len(self.history) > self.window_size:
            old_x, old_reward = self.history.popleft()
            self.A -= np.outer(old_x, old_x)
            self.b -= old_reward * old_x


class DiscountedLinUCB(StandardLinUCB):
    def __init__(self, dimension, gamma, rng, lambda_reg=1.0, alpha=1.0):
        super().__init__(dimension, lambda_reg=lambda_reg, alpha=alpha, rng=rng)
        self.gamma = gamma
        self.C = lambda_reg * self.I

    def scores(self, X):
        projected = X @ np.linalg.inv(self.A)
        variance = np.sum((projected @ self.C) * projected, axis=1)
        return projected @ self.b + self.alpha * np.sqrt(np.maximum(variance, 0))

    def update(self, x, reward):
        outer = np.outer(x, x)
        self.A = self.gamma * self.A + outer + (1 - self.gamma) * self.lambda_reg * self.I
        self.b = self.gamma * self.b + reward * x

        self.C = (
            self.gamma**2 * self.C
            + outer
            + (1 - self.gamma**2) * self.lambda_reg * self.I
        )


class EpsilonGreedy(StandardLinUCB):
    def __init__(self, dimension, rng, epsilon=0.1, lambda_reg=1.0):
        super().__init__(dimension, lambda_reg=lambda_reg, alpha=0.0, rng=rng)
        self.epsilon = epsilon

    def select(self, X):
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(X)))
        return _argmax(self.predicted_rewards(X), self.rng)
