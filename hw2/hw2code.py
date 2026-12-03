from math import ceil
from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


def find_best_split(feature_vector, target_vector, *, min_samples_leaf=1):
    feature_vector = np.asarray(feature_vector, dtype=float)
    target_vector = np.asarray(target_vector)
    order = np.argsort(feature_vector)
    values = feature_vector[order]
    sizes = np.flatnonzero(values[1:] > values[:-1]) + 1
    right_sizes = len(values) - sizes
    allowed = (sizes >= min_samples_leaf) & (right_sizes >= min_samples_leaf)
    sizes, right_sizes = sizes[allowed], right_sizes[allowed]

    if sizes.size == 0:
        return np.empty(0), np.empty(0), None, None

    lower, upper = values[sizes - 1], values[sizes]
    thresholds = lower / 2 + upper / 2
    thresholds = np.where(thresholds > lower, thresholds, upper)

    positives = np.cumsum(target_vector[order] == 1, dtype=float)
    left_positive = positives[sizes - 1]
    right_positive = positives[-1] - left_positive
    left_pairs = left_positive * (sizes - left_positive)
    right_pairs = right_positive * (right_sizes - right_positive)
    ginis = -2 * (left_pairs * right_sizes + right_pairs * sizes) / (
        sizes.astype(float) * right_sizes * len(values)
    )
    best = np.argmax(ginis)
    return thresholds, ginis, thresholds[best], ginis[best]


def _sample_limit(value, n_samples, minimum, name, *, allow_full_fraction=False):
    if value is None:
        return minimum
    if isinstance(value, Integral):
        if not isinstance(value, bool) and value >= minimum:
            return value
    elif isinstance(value, Real) and 0 < value <= 1:
        if value < 1 or allow_full_fraction:
            return max(minimum, ceil(value * n_samples))
    interval = "(0, 1]" if allow_full_fraction else "(0, 1)"
    raise ValueError(f"{name} must be an integer >= {minimum} or a fraction in {interval}")


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if any(feature_type not in ("real", "categorical") for feature_type in feature_types):
            raise ValueError("There is unknown feature type")
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        class_counts = np.bincount(sub_y, minlength=2)
        reached_depth = self.max_depth is not None and depth >= self.max_depth
        if np.any(class_counts == 0) or reached_depth or len(sub_y) < self._min_split_size:
            node["type"] = "terminal"
            node["class"] = self.classes_[class_counts.argmax()]
            return

        best_gini = -np.inf
        best_split = None
        best_rule = None
        for feature, feature_type in enumerate(self.feature_types):
            column = sub_X[:, feature]
            if feature_type == "real":
                feature_vector = column.astype(float, copy=False)
            else:
                categories, codes, counts = np.unique(
                    column, return_inverse=True, return_counts=True
                )
                if len(categories) == 1:
                    continue
                positive_counts = np.bincount(codes, weights=sub_y, minlength=len(counts))
                ordered = np.argsort(positive_counts / counts, kind="stable")
                ranks = np.empty_like(ordered)
                ranks[ordered] = np.arange(len(ordered))
                feature_vector = ranks[codes]

            _, _, threshold, gini = find_best_split(
                feature_vector, sub_y, min_samples_leaf=self._min_leaf_size
            )
            if threshold is None or gini <= best_gini:
                continue

            best_gini = gini
            best_split = feature_vector < threshold
            best_rule = {"feature_split": feature}
            if feature_type == "real":
                best_rule["threshold"] = threshold
            else:
                best_rule["categories_split"] = frozenset(categories[ranks < threshold])

        if best_split is None:
            node["type"] = "terminal"
            node["class"] = self.classes_[class_counts.argmax()]
            return

        node.update(best_rule)
        node["type"] = "nonterminal"
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[best_split], sub_y[best_split], node["left_child"], depth + 1)
        right_split = ~best_split
        self._fit_node(sub_X[right_split], sub_y[right_split], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        while node["type"] == "nonterminal":
            value = x[node["feature_split"]]
            if "threshold" in node:
                goes_left = float(value) < node["threshold"]
            else:
                goes_left = value in node["categories_split"]
            node = node["left_child"] if goes_left else node["right_child"]
        return node["class"]

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=None)
        if len(self.feature_types) != X.shape[1]:
            raise ValueError("feature_types must specify a type for every feature")
        if self.max_depth is not None and (
            isinstance(self.max_depth, bool)
            or not isinstance(self.max_depth, Integral)
            or self.max_depth < 1
        ):
            raise ValueError("max_depth must be a positive integer or None")

        classes, encoded_y = np.unique(y, return_inverse=True)
        if len(classes) > 2:
            raise ValueError("DecisionTree supports binary classification only")
        self._min_leaf_size = _sample_limit(
            self.min_samples_leaf, len(y), 1, "min_samples_leaf"
        )
        self._min_split_size = max(
            2 * self._min_leaf_size,
            _sample_limit(
                self.min_samples_split, len(y), 2, "min_samples_split", allow_full_fraction=True
            ),
        )
        self.classes_ = classes
        self.n_features_in_ = X.shape[1]
        self._tree = {}
        self._fit_node(X, encoded_y, self._tree)
        return self

    def predict(self, X):
        check_is_fitted(self, ("classes_", "n_features_in_"))
        X = check_array(X, dtype=None)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X must have {self.n_features_in_} features")
        return np.array([self._predict_node(x, self._tree) for x in X], dtype=self.classes_.dtype)
