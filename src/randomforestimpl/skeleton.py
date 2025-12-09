"""
Random Forest implementation from scratch (classification only).

This module provides:

- DecisionTreeClassifier: a simple CART-like tree using Gini impurity.
- RandomForestClassifier: an ensemble of trees with bootstrap sampling
  and random feature sub-sampling.

The API is loosely inspired by scikit-learn:

- fit(X, y)
- predict(X)
- predict_proba(X)

X is expected to be a 2D NumPy array (n_samples, n_features),
y is a 1D NumPy array (n_samples,) with integer class labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, List, Tuple

import numpy as np


@dataclass
class _TreeNode:
    """A single node in a decision tree."""

    gini: float
    num_samples: int
    num_samples_per_class: np.ndarray
    predicted_class: int
    feature_index: Optional[int] = None
    threshold: Optional[float] = None
    left: Optional["_TreeNode"] = None
    right: Optional["_TreeNode"] = None


class DecisionTreeClassifier:
    """
    A simple binary decision tree classifier using Gini impurity.

    Parameters
    ----------
    max_depth : int, optional
        Maximum depth of the tree. If None, nodes are expanded until all leaves
        are pure or contain fewer than `min_samples_split` samples.
    min_samples_split : int, default=2
        Minimum number of samples required to split an internal node.
    max_features : int or None, optional
        Number of features to consider when looking for the best split.
        If None, all features are considered.
    random_state : int, optional
        Random seed for reproducibility.
    """

    def __init__(
        self,
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        max_features: Optional[int] = None,
        random_state: Optional[int] = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state

        self.n_classes_: Optional[int] = None
        self.n_features_: Optional[int] = None
        self.tree_: Optional[_TreeNode] = None
        self._rng = np.random.default_rng(random_state)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTreeClassifier":
        """
        Build a decision tree classifier from the training set (X, y).

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            Training vectors.
        y : np.ndarray, shape (n_samples,)
            Target values (class labels).

        Returns
        -------
        self : DecisionTreeClassifier
            Fitted classifier.
        """
        X = np.asarray(X)
        y = np.asarray(y)

        self.n_classes_ = int(np.max(y)) + 1
        self.n_features_ = X.shape[1]

        if self.max_features is None:
            self.max_features_ = self.n_features_
        else:
            self.max_features_ = min(self.max_features, self.n_features_)

        self.tree_ = self._grow_tree(X, y, depth=0)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class for X.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)

        Returns
        -------
        y_pred : np.ndarray, shape (n_samples,)
            Predicted class labels.
        """
        X = np.asarray(X)
        return np.array([self._predict_row(row) for row in X])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities for X.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)

        Returns
        -------
        proba : np.ndarray, shape (n_samples, n_classes)
        """
        X = np.asarray(X)
        proba = []
        for row in X:
            node = self._traverse(self.tree_, row)
            counts = node.num_samples_per_class.astype(float)
            proba.append(counts / counts.sum())
        return np.vstack(proba)

    # ===== internal helpers =====

    def _gini(self, y: np.ndarray) -> float:
        """Compute Gini impurity of a label array y."""
        m = len(y)
        if m == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        p = counts / m
        return 1.0 - np.sum(p**2)

    def _best_split(
        self, X: np.ndarray, y: np.ndarray
    ) -> Tuple[Optional[int], Optional[float]]:
        """Find the best split for a node. Returns (feature_index, threshold)."""
        m, n = X.shape
        if m < self.min_samples_split:
            return None, None

        # select subset of features
        feature_indices = self._rng.choice(
            n, size=self.max_features_, replace=False
        )

        best_gini = 1.0
        best_idx, best_thr = None, None

        for idx in feature_indices:
            # sort data along feature idx
            sorted_indices = np.argsort(X[:, idx])
            x_sorted = X[sorted_indices, idx]
            y_sorted = y[sorted_indices]

            # candidate splits are between distinct feature values
            for i in range(1, m):
                if x_sorted[i] == x_sorted[i - 1]:
                    continue

                thr = 0.5 * (x_sorted[i] + x_sorted[i - 1])

                y_left = y_sorted[:i]
                y_right = y_sorted[i:]

                g_left = self._gini(y_left)
                g_right = self._gini(y_right)
                g = (i * g_left + (m - i) * g_right) / m

                if g < best_gini:
                    best_gini = g
                    best_idx = idx
                    best_thr = thr

        return best_idx, best_thr

    def _grow_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> _TreeNode:
        num_samples_per_class = np.bincount(
            y, minlength=self.n_classes_
        )  # type: ignore[arg-type]
        predicted_class = int(np.argmax(num_samples_per_class))
        node = _TreeNode(
            gini=self._gini(y),
            num_samples=y.size,
            num_samples_per_class=num_samples_per_class,
            predicted_class=predicted_class,
        )

        # stopping criteria
        if self.max_depth is not None and depth >= self.max_depth:
            return node
        if node.gini == 0.0:
            return node
        if y.size < self.min_samples_split:
            return node

        idx, thr = self._best_split(X, y)
        if idx is None:
            return node

        indices_left = X[:, idx] < thr  # type: ignore[operator]
        X_left, y_left = X[indices_left], y[indices_left]
        X_right, y_right = X[~indices_left], y[~indices_left]

        if X_left.size == 0 or X_right.size == 0:
            return node

        node.feature_index = idx
        node.threshold = thr
        node.left = self._grow_tree(X_left, y_left, depth + 1)
        node.right = self._grow_tree(X_right, y_right, depth + 1)
        return node

    def _traverse(self, node: _TreeNode, x: np.ndarray) -> _TreeNode:
        """Traverse the tree for a single sample x."""
        while node.left is not None and node.right is not None:
            assert node.feature_index is not None
            assert node.threshold is not None
            if x[node.feature_index] < node.threshold:
                node = node.left
            else:
                node = node.right
        return node

    def _predict_row(self, x: np.ndarray) -> int:
        node = self._traverse(self.tree_, x)  # type: ignore[arg-type]
        return node.predicted_class


class RandomForestClassifier:
    """
    Random Forest classifier (from scratch).

    Parameters
    ----------
    n_estimators : int, default=100
        Number of trees in the forest.
    max_depth : int, optional
        Maximum depth of each tree.
    min_samples_split : int, default=2
        Minimum number of samples required to split a node.
    max_features : int or None, optional
        Number of features to consider when looking for the best split.
        If None, use sqrt(n_features) (common heuristic for classification).
    bootstrap : bool, default=True
        Whether to use bootstrap samples for building trees.
    random_state : int, optional
        Controls randomness of the estimator.

    Notes
    -----
    This implementation is intentionally simple for educational purposes.
    It does not implement all optimizations found in scikit-learn.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        max_features: Optional[int] = None,
        bootstrap: bool = True,
        random_state: Optional[int] = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state

        self.estimators_: List[DecisionTreeClassifier] = []
        self.n_features_: Optional[int] = None
        self.n_classes_: Optional[int] = None
        self._rng = np.random.default_rng(random_state)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestClassifier":
        """
        Build a forest of trees from the training set (X, y).

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
        y : np.ndarray, shape (n_samples,)

        Returns
        -------
        self : RandomForestClassifier
        """
        X = np.asarray(X)
        y = np.asarray(y)

        n_samples, n_features = X.shape
        self.n_features_ = n_features
        self.n_classes_ = int(np.max(y)) + 1

        # default max_features ~ sqrt(n_features)
        if self.max_features is None:
            max_features_tree = int(np.sqrt(n_features))
        else:
            max_features_tree = self.max_features

        self.estimators_ = []

        for i in range(self.n_estimators):
            if self.bootstrap:
                indices = self._rng.integers(0, n_samples, size=n_samples)
                X_sample = X[indices]
                y_sample = y[indices]
            else:
                X_sample = X
                y_sample = y

            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=max_features_tree,
                random_state=self._rng.integers(0, 1_000_000),
            )
            tree.fit(X_sample, y_sample)
            self.estimators_.append(tree)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class for X by majority vote over trees.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)

        Returns
        -------
        y_pred : np.ndarray, shape (n_samples,)
        """
        X = np.asarray(X)
        all_preds = np.array([tree.predict(X) for tree in self.estimators_])
        # shape: (n_estimators, n_samples)
        # majority vote along axis=0
        n_samples = X.shape[0]
        y_pred = np.empty(n_samples, dtype=int)
        for i in range(n_samples):
            values, counts = np.unique(all_preds[:, i], return_counts=True)
            y_pred[i] = values[np.argmax(counts)]
        return y_pred

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities for X by averaging probabilities from all trees.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)

        Returns
        -------
        proba : np.ndarray, shape (n_samples, n_classes)
        """
        X = np.asarray(X)
        probas = np.array([tree.predict_proba(X) for tree in self.estimators_])
        # average over estimators
        return np.mean(probas, axis=0)
