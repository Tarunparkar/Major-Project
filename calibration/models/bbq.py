"""
BBQ — Bayesian Binning into Quantiles Calibration
===================================================
Reference: Naeini, Cooper & Hauskrecht (2015),
           "Obtaining Well Calibrated Probabilities Using Bayesian Binning."
           AAAI 2015.

Core idea:
    Instead of committing to one fixed binning scheme, BBQ evaluates ALL
    possible binning partitions of the probability space (up to max_bins),
    scores each scheme with a BIC-penalised log-likelihood (acting as an
    approximate Bayes factor), and returns a Bayesian Model Averaged (BMA)
    prediction — a weighted combination of every scheme's prediction where the
    weights are proportional to exp(BIC/2).

This avoids the arbitrary bin-width choice that plagues ordinary histogram or
quantile-binning calibration.

Usage
-----
    from calibration.models.bbq import BBQCalibrator

    bbq = BBQCalibrator(max_bins=15)
    bbq.fit(y_prob_train, y_true_train)        # both in [0, 1]
    calibrated = bbq.predict(y_prob_test)      # returns array in [0, 1]
"""

import numpy as np
from typing import List, Tuple


class _BinScheme:
    """
    Represents one candidate binning of the probability space.

    Parameters
    ----------
    n_bins : int
        Number of equal-quantile bins to create from the training probabilities.
    y_prob_sorted : np.ndarray
        Training probabilities, ALREADY sorted ascending.
    y_true_sorted : np.ndarray
        Training labels re-ordered to match the sorted probabilities.
    """

    def __init__(
        self,
        n_bins: int,
        y_prob_sorted: np.ndarray,
        y_true_sorted: np.ndarray,
    ) -> None:
        self.n_bins = n_bins
        n = len(y_prob_sorted)

        # Build quantile-based bin edges from training data
        quantile_edges = np.linspace(0, 100, n_bins + 1)
        edges = np.percentile(y_prob_sorted, quantile_edges)
        # Ensure strict boundaries
        edges[0] = 0.0
        edges[-1] = 1.0 + 1e-10
        self.edges = edges

        # For each bin: store (bin_mean_prob, fraction_positive, bin_count)
        self.bin_stats: List[Tuple[float, float, int]] = []

        log_likelihood = 0.0
        k = 0  # number of non-empty bins (free parameters)

        for i in range(n_bins):
            mask = (y_prob_sorted >= edges[i]) & (y_prob_sorted < edges[i + 1])
            n_bin = int(np.sum(mask))
            if n_bin == 0:
                self.bin_stats.append((0.5, 0.5, 0))
                continue

            y_bin = y_true_sorted[mask]
            p_bin = y_prob_sorted[mask]
            theta = np.mean(y_bin)                      # calibrated fraction
            mean_prob = np.mean(p_bin)                  # mean raw prob in bin

            # Binomial log-likelihood for this bin
            theta_clipped = np.clip(theta, 1e-15, 1 - 1e-15)
            n_pos = int(np.sum(y_bin))
            n_neg = n_bin - n_pos
            log_likelihood += n_pos * np.log(theta_clipped) + n_neg * np.log(1 - theta_clipped)

            self.bin_stats.append((mean_prob, theta, n_bin))
            k += 1  # one free parameter per non-empty bin

        # BIC = 2 * log_likelihood  -  k * log(n)
        # (We maximise, so higher BIC = better model)
        self.bic = 2.0 * log_likelihood - k * np.log(max(n, 1))

    def predict(self, y_prob: np.ndarray) -> np.ndarray:
        """Map raw probabilities to calibrated values using this scheme."""
        calibrated = np.empty_like(y_prob, dtype=float)
        for j, p in enumerate(y_prob):
            # Find which bin this probability falls into
            assigned = False
            for i, (mean_prob, theta, n_bin) in enumerate(self.bin_stats):
                if self.edges[i] <= p < self.edges[i + 1]:
                    calibrated[j] = theta
                    assigned = True
                    break
            if not assigned:
                # Edge case: p == 1.0 exactly → last bin
                calibrated[j] = self.bin_stats[-1][1]
        return calibrated


class BBQCalibrator:
    """
    Bayesian Binning into Quantiles (BBQ) calibrator.

    Evaluates ``max_bins`` candidate binning schemes (from 1 bin up to
    ``max_bins`` bins), scores each with an approximate Bayes factor
    (via BIC), and produces a Bayesian Model Averaged (BMA) prediction.

    Parameters
    ----------
    max_bins : int
        Maximum number of quantile bins to consider (inclusive).
        Each candidate k in {1, 2, …, max_bins} is evaluated.
    """

    def __init__(self, max_bins: int = 15) -> None:
        self.max_bins = max_bins
        self._schemes: List[_BinScheme] = []
        self._weights: np.ndarray = np.array([])

    # ------------------------------------------------------------------
    def fit(self, y_prob: np.ndarray, y_true: np.ndarray) -> "BBQCalibrator":
        """
        Train BBQ on a fold's training data.

        Parameters
        ----------
        y_prob : np.ndarray, shape (n,)
            Raw model probabilities in [0, 1].
        y_true : np.ndarray, shape (n,)
            Binary ground-truth labels {0, 1}.

        Returns
        -------
        self
        """
        y_prob = np.asarray(y_prob, dtype=float)
        y_true = np.asarray(y_true, dtype=float)

        # Sort by probability once; share across all schemes
        sort_idx = np.argsort(y_prob)
        y_prob_sorted = y_prob[sort_idx]
        y_true_sorted = y_true[sort_idx]

        self._schemes = []
        bic_scores = []

        n = len(y_prob)
        for k in range(1, self.max_bins + 1):
            # Need at least k samples (one per bin)
            if k > n:
                break
            scheme = _BinScheme(k, y_prob_sorted, y_true_sorted)
            self._schemes.append(scheme)
            bic_scores.append(scheme.bic)

        # Bayesian Model Averaging weights: w_k ∝ exp((BIC_k - max_BIC) / 2)
        # Subtracting max_BIC for numerical stability
        bic_arr = np.array(bic_scores)
        log_weights = (bic_arr - bic_arr.max()) / 2.0
        weights = np.exp(log_weights)
        self._weights = weights / weights.sum()

        return self

    # ------------------------------------------------------------------
    def predict(self, y_prob: np.ndarray) -> np.ndarray:
        """
        Return BMA-calibrated probabilities.

        Parameters
        ----------
        y_prob : np.ndarray, shape (n,)
            Raw model probabilities in [0, 1].

        Returns
        -------
        calibrated : np.ndarray, shape (n,)
            Calibrated probabilities in [0, 1].
        """
        if not self._schemes:
            raise RuntimeError("BBQCalibrator has not been fitted yet. Call fit() first.")

        y_prob = np.asarray(y_prob, dtype=float)
        # Weighted sum of each scheme's predictions
        calibrated = np.zeros(len(y_prob), dtype=float)
        for scheme, w in zip(self._schemes, self._weights):
            calibrated += w * scheme.predict(y_prob)

        return np.clip(calibrated, 0.0, 1.0)
