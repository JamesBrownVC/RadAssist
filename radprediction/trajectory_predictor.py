"""
PatientTrajectoryPredictor
==========================

Predicts the future state of a target patient by modeling their historical
trajectory as a dynamic linear combination of K reference profiles whose
futures are already known.

Mathematical Foundation:
    - State-Space Models / Kalman Filter analogy
    - Time-Varying Coefficient Regression
    - Functional Data Analysis (FDA)

Notation:
    N : Number of clinical variables (rows)
    T : Number of historical time steps for the target patient
    H : Forecast horizon (future time steps to predict)
    K : Number of reference profiles
    A ∈ R^{N×T}       : Target patient historical matrix (may contain NaN)
    X_k ∈ R^{N×(T+H)} : Reference profile k (known past + future, may be incomplete)
    β ∈ R^{K×T}        : Historical coefficients (learned)
    β̂ ∈ R^{K×H}        : Future coefficients (forecasted)
    Â ∈ R^{N×H}        : Predicted future states of the target patient
"""

import numpy as np
from scipy.optimize import nnls
from typing import Literal, Optional
import warnings


class PatientTrajectoryPredictor:
    """
    Predicts patient futures via dynamic linear combination of reference profiles.

    Pipeline:
        Step 1: Temporal slicing — decompose matrices column-by-column
        Step 2: NNLS — learn historical coefficients β at each time t
        Step 3: Forecast β into the future using linear regression or exponential smoothing
        Step 4: Reconstruct — multiply forecasted β by known future reference data

    Parameters
    ----------
    normalize_weights : bool, default=True
        If True, normalize β at each time step so they sum to 1
        (interpretable as composition percentages).
    forecast_method : {'linear', 'exponential_smoothing'}, default='linear'
        Method used to project coefficients β into the future.
        - 'linear': numpy.polyfit with degree 1
        - 'exponential_smoothing': Holt-Winters from statsmodels
    smoothing_level : float, default=0.8
        Alpha parameter for exponential smoothing (only used if forecast_method='exponential_smoothing').
    smoothing_trend : float, default=0.2
        Beta parameter for exponential smoothing trend component.

    Attributes
    ----------
    beta_historical_ : np.ndarray, shape (K, T)
        Learned historical coefficients after fitting.
    beta_forecast_ : np.ndarray, shape (K, H)
        Forecasted future coefficients.
    residuals_ : np.ndarray, shape (T,)
        Reconstruction error ||A_t - M_t @ β_t||₂ at each historical time step.
    prediction_ : np.ndarray, shape (N, H)
        The final predicted future matrix for the target patient.
    prediction_ci_ : dict or None
        Confidence intervals from bootstrap. Keys: 'lower', 'upper' (N, H).
    beta_ci_ : dict or None
        Confidence intervals on historical betas. Keys: 'lower', 'upper' (K, T).
    beta_forecast_ci_ : dict or None
        Confidence intervals on forecasted betas. Keys: 'lower', 'upper' (K, H).
    n_observed_ : np.ndarray, shape (T,)
        Number of observed (non-NaN) variables at each historical time step.
    """

    def __init__(
        self,
        normalize_weights: bool = True,
        forecast_method: Literal["linear", "exponential_smoothing"] = "linear",
        smoothing_level: float = 0.8,
        smoothing_trend: float = 0.2,
    ):
        self.normalize_weights = normalize_weights
        self.forecast_method = forecast_method
        self.smoothing_level = smoothing_level
        self.smoothing_trend = smoothing_trend

        # Attributes set after fit/predict
        self.beta_historical_: Optional[np.ndarray] = None
        self.beta_forecast_: Optional[np.ndarray] = None
        self.residuals_: Optional[np.ndarray] = None
        self.prediction_: Optional[np.ndarray] = None
        self.n_observed_: Optional[np.ndarray] = None

        # Uncertainty attributes (set by predict_with_uncertainty)
        self.prediction_ci_: Optional[dict] = None
        self.beta_ci_: Optional[dict] = None
        self.beta_forecast_ci_: Optional[dict] = None

    # ──────────────────────────────────────────────────────────────────
    # STEP 1 + 2: Fit — Learn historical coefficients via NNLS
    # ──────────────────────────────────────────────────────────────────

    def _solve_nnls_at_t(
        self, a_t: np.ndarray, X_profiles: list[np.ndarray], t: int, K: int
    ) -> tuple[np.ndarray, float]:
        """
        Solve NNLS for a single time step, handling missing data in A
        and incomplete profiles (profiles that don't extend to time t).

        Returns (beta_t, residual) where beta_t has length K.
        """
        # Determine which profiles are available at this time step
        available = [k for k in range(K) if X_profiles[k].shape[1] > t]

        if not available:
            # No profiles cover this timestep — return uniform
            beta_t = np.ones(K) / K if self.normalize_weights else np.ones(K)
            return beta_t, np.nan

        # Build mask for observed (non-NaN) variables in target
        valid_target = ~np.isnan(a_t)

        # Also mask out rows where any available profile has NaN
        for k in available:
            valid_target &= ~np.isnan(X_profiles[k][:, t])

        n_valid = valid_target.sum()
        if n_valid == 0:
            # Entirely missing timestep
            beta_t = np.ones(K) / K if self.normalize_weights else np.ones(K)
            return beta_t, np.nan

        # Filter to observed rows
        a_obs = a_t[valid_target]
        M_obs = np.column_stack([X_profiles[k][valid_target, t] for k in available])

        # Solve NNLS on observed subset
        beta_available, residual = nnls(M_obs, a_obs)

        # Normalize over available profiles
        if self.normalize_weights:
            weight_sum = beta_available.sum()
            if weight_sum > 1e-12:
                beta_available = beta_available / weight_sum

        # Map back to full K-length vector
        beta_t = np.zeros(K)
        for i, k in enumerate(available):
            beta_t[k] = beta_available[i]

        return beta_t, residual

    def fit(
        self,
        A: np.ndarray,
        X_profiles: list[np.ndarray],
    ) -> "PatientTrajectoryPredictor":
        """
        Step 1 & 2: Learn historical coefficients β from target patient A
        and reference profiles X.

        Handles missing data (NaN) in A and incomplete profiles that don't
        span the full time range. At each time step, NNLS is solved using
        only observed variables and available profiles.

        Parameters
        ----------
        A : np.ndarray, shape (N, T)
            Target patient historical data matrix. May contain NaN for
            missing observations.
        X_profiles : list of np.ndarray
            K reference profile matrices. Each has shape (N, T_k) where
            T_k >= 1. Profiles may have different numbers of columns
            (incomplete profiles). Profiles with T_k >= T have full
            historical coverage; those with T_k < T are only used for
            timesteps they cover.

        Returns
        -------
        self
        """
        N, T = A.shape
        K = len(X_profiles)

        # Validate row dimensions
        for k, X_k in enumerate(X_profiles):
            if X_k.shape[0] != N:
                raise ValueError(
                    f"Profile {k} has {X_k.shape[0]} variables (rows), "
                    f"but target patient has {N}. They must match."
                )

        # Check that at least one profile covers each timestep
        profile_lengths = [X_k.shape[1] for X_k in X_profiles]
        max_coverage = max(profile_lengths)
        if max_coverage < T:
            raise ValueError(
                f"No profile covers all {T} time steps. Longest profile "
                f"has {max_coverage} columns. At least one profile must "
                f"have >= T columns."
            )

        # Store dimensions
        self._N = N
        self._T = T
        self._K = K
        self._X_profiles = X_profiles
        self._profile_lengths = profile_lengths

        # Initialize
        beta = np.zeros((K, T))
        residuals = np.zeros(T)
        n_observed = np.zeros(T, dtype=int)

        # ── STEP 1 + 2: For each time step, solve NNLS ──
        for t in range(T):
            a_t = A[:, t]

            # Count observed variables (for diagnostics)
            valid = ~np.isnan(a_t)
            n_observed[t] = valid.sum()

            beta_t, residual = self._solve_nnls_at_t(a_t, X_profiles, t, K)

            beta[:, t] = beta_t
            residuals[t] = residual

        self.beta_historical_ = beta
        self.residuals_ = residuals
        self.n_observed_ = n_observed

        return self

    # ──────────────────────────────────────────────────────────────────
    # STEP 3: Forecast coefficients β into the future
    # ──────────────────────────────────────────────────────────────────

    def _forecast_linear(
        self, series: np.ndarray, H: int, t_indices: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Forecast a 1D time series H steps ahead using linear regression.

        Parameters
        ----------
        series : np.ndarray, shape (T,) or shorter if filtered
            Historical values of one coefficient.
        H : int
            Number of future steps to predict.
        t_indices : np.ndarray or None
            The actual time indices corresponding to series values.
            If None, uses arange(len(series)).

        Returns
        -------
        np.ndarray, shape (H,)
        """
        if t_indices is None:
            t_indices = np.arange(len(series))

        T_full = self._T
        t_future = np.arange(T_full, T_full + H)

        coeffs = np.polyfit(t_indices, series, deg=1)
        return np.polyval(coeffs, t_future)

    def _forecast_exponential_smoothing(
        self, series: np.ndarray, H: int
    ) -> np.ndarray:
        """
        Forecast a 1D time series H steps ahead using Holt-Winters
        exponential smoothing (additive trend, no seasonality).
        """
        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing
        except ImportError:
            warnings.warn(
                "statsmodels not installed. Falling back to linear forecast. "
                "Install with: pip install statsmodels",
                stacklevel=2,
            )
            return self._forecast_linear(series, H)

        if len(series) < 3 or np.std(series) < 1e-12:
            return self._forecast_linear(series, H)

        model = ExponentialSmoothing(
            series,
            trend="add",
            seasonal=None,
            initialization_method="estimated",
        )
        fitted = model.fit(
            smoothing_level=self.smoothing_level,
            smoothing_trend=self.smoothing_trend,
            optimized=False,
        )
        return fitted.forecast(H)

    def _forecast_coefficients(self, H: int) -> np.ndarray:
        """
        Forecast all K coefficient time series H steps into the future.

        For profiles that were unavailable at some historical timesteps
        (incomplete profiles), the forecast uses only the timesteps where
        the profile had data.
        """
        K = self._K
        T = self._T
        beta_hat = np.zeros((K, H))

        for k in range(K):
            series_full = self.beta_historical_[k, :]

            # Determine which timesteps this profile had data for
            profile_len = self._profile_lengths[k]
            available_t = min(profile_len, T)

            # Use only the timesteps where this profile was available
            t_indices = np.arange(available_t)
            series = series_full[:available_t]

            # Filter out NaN residual timesteps (where beta was set by fallback)
            valid_mask = ~np.isnan(self.residuals_[:available_t])
            if valid_mask.sum() >= 2:
                t_indices = t_indices[valid_mask]
                series = series[valid_mask]
            elif valid_mask.sum() == 1:
                # Only one valid point — constant forecast
                beta_hat[k, :] = series[valid_mask][0]
                continue
            elif series.size == 0:
                continue

            if self.forecast_method == "linear":
                beta_hat[k, :] = self._forecast_linear(series, H, t_indices)
            elif self.forecast_method == "exponential_smoothing":
                beta_hat[k, :] = self._forecast_exponential_smoothing(series, H)
            else:
                raise ValueError(
                    f"Unknown forecast_method: '{self.forecast_method}'. "
                    f"Use 'linear' or 'exponential_smoothing'."
                )

        # ── POST-PREDICTION CONSTRAINTS ──
        beta_hat = np.maximum(beta_hat, 0.0)

        if self.normalize_weights:
            for h in range(H):
                col_sum = beta_hat[:, h].sum()
                if col_sum > 1e-12:
                    beta_hat[:, h] /= col_sum

        return beta_hat

    # ──────────────────────────────────────────────────────────────────
    # STEP 4: Reconstruct — Predict future patient states
    # ──────────────────────────────────────────────────────────────────

    def predict(self, H: int) -> np.ndarray:
        """
        Steps 3 & 4: Forecast coefficients, then reconstruct future states.

        Handles incomplete profiles: if a profile doesn't extend to a future
        timestep, it is excluded from reconstruction at that step (its weight
        is redistributed among available profiles).

        Parameters
        ----------
        H : int
            Number of future time steps to predict.

        Returns
        -------
        np.ndarray, shape (N, H)
            Predicted future matrix for the target patient.
        """
        if self.beta_historical_ is None:
            raise RuntimeError("Must call fit() before predict().")

        T = self._T
        N = self._N
        K = self._K

        # Check which profiles have enough future data
        profiles_with_future = []
        profiles_without_future = []
        for k, X_k in enumerate(self._X_profiles):
            if X_k.shape[1] >= T + H:
                profiles_with_future.append(k)
            else:
                profiles_without_future.append(k)

        if not profiles_with_future:
            raise ValueError(
                f"No profiles have enough columns for H={H} prediction. "
                f"Need at least T+H={T + H} columns."
            )

        if profiles_without_future:
            warnings.warn(
                f"Profiles {profiles_without_future} lack full future data "
                f"(need {T + H} cols). They will be excluded from "
                f"reconstruction at timesteps they don't cover.",
                stacklevel=2,
            )

        # Step 3: Forecast β
        self.beta_forecast_ = self._forecast_coefficients(H)

        # Step 4: Reconstruct future states
        A_hat = np.zeros((N, H))

        for i in range(H):
            future_t = T + i

            # Determine which profiles are available at this future timestep
            available = [
                k for k in range(K)
                if self._X_profiles[k].shape[1] > future_t
            ]

            if not available:
                warnings.warn(
                    f"No profiles available at future timestep {future_t}. "
                    f"Prediction will be zero.",
                    stacklevel=2,
                )
                continue

            # Build design matrix from available profiles
            M_future = np.column_stack(
                [self._X_profiles[k][:, future_t] for k in available]
            )

            # Get weights for available profiles, renormalize
            beta_i = np.array([self.beta_forecast_[k, i] for k in available])
            if self.normalize_weights:
                b_sum = beta_i.sum()
                if b_sum > 1e-12:
                    beta_i = beta_i / b_sum

            A_hat[:, i] = M_future @ beta_i

        self.prediction_ = A_hat
        return A_hat

    # ──────────────────────────────────────────────────────────────────
    # Uncertainty Quantification via Bootstrap
    # ──────────────────────────────────────────────────────────────────

    def predict_with_uncertainty(
        self,
        A: np.ndarray,
        X_profiles: list[np.ndarray],
        H: int,
        n_bootstrap: int = 200,
        confidence: float = 0.95,
        random_state: Optional[int] = None,
    ) -> dict:
        """
        Fit, predict, and estimate confidence intervals via bootstrap.

        Resamples clinical variables (rows) with replacement, re-fits NNLS,
        re-forecasts, and re-reconstructs for each bootstrap iteration.
        Produces percentile-based confidence intervals on betas and predictions.

        Parameters
        ----------
        A : np.ndarray, shape (N, T)
            Target patient historical data (may contain NaN).
        X_profiles : list of np.ndarray
            Reference profiles (may be incomplete).
        H : int
            Forecast horizon.
        n_bootstrap : int, default=200
            Number of bootstrap iterations.
        confidence : float, default=0.95
            Confidence level for intervals (e.g. 0.95 = 95% CI).
        random_state : int or None
            Random seed for reproducibility.

        Returns
        -------
        dict with keys:
            'prediction': np.ndarray (N, H) — point estimate
            'prediction_ci': {'lower': (N, H), 'upper': (N, H)}
            'beta_historical_ci': {'lower': (K, T), 'upper': (K, T)}
            'beta_forecast_ci': {'lower': (K, H), 'upper': (K, H)}
        """
        # First, run the normal fit + predict for point estimates
        self.fit(A, X_profiles)
        self.predict(H)

        N, T = A.shape
        K = len(X_profiles)
        rng = np.random.RandomState(random_state)

        alpha = (1 - confidence) / 2

        # Storage for bootstrap samples
        beta_hist_samples = np.zeros((n_bootstrap, K, T))
        beta_fore_samples = np.zeros((n_bootstrap, K, H))
        pred_samples = np.zeros((n_bootstrap, N, H))

        for b in range(n_bootstrap):
            # Resample rows (clinical variables) with replacement
            idx = rng.choice(N, size=N, replace=True)
            A_boot = A[idx, :]
            X_boot = [X_k[idx, :] for X_k in X_profiles]

            # Create a temporary predictor to avoid clobbering self
            tmp = PatientTrajectoryPredictor(
                normalize_weights=self.normalize_weights,
                forecast_method=self.forecast_method,
                smoothing_level=self.smoothing_level,
                smoothing_trend=self.smoothing_trend,
            )

            try:
                tmp.fit(A_boot, X_boot)
                tmp.predict(H)

                beta_hist_samples[b] = tmp.beta_historical_
                beta_fore_samples[b] = tmp.beta_forecast_
                pred_samples[b] = tmp.prediction_
            except Exception:
                # If a bootstrap sample fails (e.g. degenerate),
                # use the point estimate
                beta_hist_samples[b] = self.beta_historical_
                beta_fore_samples[b] = self.beta_forecast_
                pred_samples[b] = self.prediction_

        # Compute percentile CIs
        self.beta_ci_ = {
            "lower": np.percentile(beta_hist_samples, alpha * 100, axis=0),
            "upper": np.percentile(beta_hist_samples, (1 - alpha) * 100, axis=0),
        }
        self.beta_forecast_ci_ = {
            "lower": np.percentile(beta_fore_samples, alpha * 100, axis=0),
            "upper": np.percentile(beta_fore_samples, (1 - alpha) * 100, axis=0),
        }
        self.prediction_ci_ = {
            "lower": np.percentile(pred_samples, alpha * 100, axis=0),
            "upper": np.percentile(pred_samples, (1 - alpha) * 100, axis=0),
        }

        return {
            "prediction": self.prediction_,
            "prediction_ci": self.prediction_ci_,
            "beta_historical_ci": self.beta_ci_,
            "beta_forecast_ci": self.beta_forecast_ci_,
        }

    # ──────────────────────────────────────────────────────────────────
    # Convenience methods
    # ──────────────────────────────────────────────────────────────────

    def fit_predict(
        self,
        A: np.ndarray,
        X_profiles: list[np.ndarray],
        H: int,
    ) -> np.ndarray:
        """
        Fit on historical data and predict H future time steps.

        Parameters
        ----------
        A : np.ndarray, shape (N, T)
            Target patient historical data.
        X_profiles : list of np.ndarray
            Reference profile matrices (may be incomplete).
        H : int
            Forecast horizon.

        Returns
        -------
        np.ndarray, shape (N, H)
            Predicted future states.
        """
        self.fit(A, X_profiles)
        return self.predict(H)

    def get_full_trajectory(self, A: np.ndarray) -> np.ndarray:
        """
        Concatenate historical data A with predicted future Â.

        Parameters
        ----------
        A : np.ndarray, shape (N, T)
            Historical patient data.

        Returns
        -------
        np.ndarray, shape (N, T+H)
            Full trajectory: [A | Â]
        """
        if self.prediction_ is None:
            raise RuntimeError("Must call predict() first.")
        return np.hstack([A, self.prediction_])

    def get_dominant_profile(self, at_time: str = "last") -> int:
        """
        Return the index of the reference profile with the highest weight.

        Parameters
        ----------
        at_time : str, default='last'
            'last' = at the final historical time step,
            'mean' = averaged over all historical time steps,
            'future_mean' = averaged over forecasted time steps.

        Returns
        -------
        int
            Index k of the dominant reference profile.
        """
        if at_time == "last":
            return int(np.argmax(self.beta_historical_[:, -1]))
        elif at_time == "mean":
            return int(np.argmax(self.beta_historical_.mean(axis=1)))
        elif at_time == "future_mean":
            if self.beta_forecast_ is None:
                raise RuntimeError("Must call predict() first.")
            return int(np.argmax(self.beta_forecast_.mean(axis=1)))
        else:
            raise ValueError(f"Unknown at_time='{at_time}'.")

    def reconstruction_error(self, A: np.ndarray) -> dict:
        """
        Compute historical reconstruction quality metrics.

        Handles NaN in A by computing errors only over observed entries.

        Parameters
        ----------
        A : np.ndarray, shape (N, T)
            Original target patient matrix (may contain NaN).

        Returns
        -------
        dict with:
            'rmse_per_step': np.ndarray, shape (T,) — RMSE at each time step
            'rmse_mean': float — mean RMSE across all time steps
            'r_squared': float — overall R² score (over observed entries only)
        """
        if self.beta_historical_ is None:
            raise RuntimeError("Must call fit() first.")

        N, T = A.shape
        A_reconstructed = np.zeros((N, T))

        for t in range(T):
            # Build M_t from available profiles at this timestep
            available = [
                k for k in range(self._K)
                if self._X_profiles[k].shape[1] > t
            ]
            if not available:
                continue

            M_t = np.column_stack(
                [self._X_profiles[k][:, t] for k in available]
            )
            beta_avail = np.array([self.beta_historical_[k, t] for k in available])
            A_reconstructed[:, t] = M_t @ beta_avail

        # Compute errors only over observed (non-NaN) entries
        observed_mask = ~np.isnan(A)

        # RMSE per time step (over observed variables only)
        rmse_per_step = np.zeros(T)
        for t in range(T):
            mask_t = observed_mask[:, t]
            if mask_t.sum() > 0:
                residuals_t = A[mask_t, t] - A_reconstructed[mask_t, t]
                rmse_per_step[t] = np.sqrt(np.mean(residuals_t ** 2))
            else:
                rmse_per_step[t] = np.nan

        # Overall R² over all observed entries
        a_obs = A[observed_mask]
        a_rec_obs = A_reconstructed[observed_mask]

        if a_obs.size > 0:
            residuals_all = a_obs - a_rec_obs
            ss_res = np.sum(residuals_all ** 2)
            ss_tot = np.sum((a_obs - a_obs.mean()) ** 2)
            r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        else:
            r_squared = 0.0

        valid_rmse = rmse_per_step[~np.isnan(rmse_per_step)]
        rmse_mean = float(valid_rmse.mean()) if valid_rmse.size > 0 else 0.0

        return {
            "rmse_per_step": rmse_per_step,
            "rmse_mean": rmse_mean,
            "r_squared": float(r_squared),
        }

    def summary(self) -> str:
        """Print a human-readable summary of the model state."""
        lines = ["PatientTrajectoryPredictor Summary", "=" * 40]

        if self.beta_historical_ is not None:
            K, T = self.beta_historical_.shape
            lines.append(f"  Profiles (K):     {K}")
            lines.append(f"  Time steps (T):   {T}")
            lines.append(f"  Variables (N):    {self._N}")
            lines.append(f"  Forecast method:  {self.forecast_method}")
            lines.append(f"  Normalize:        {self.normalize_weights}")

            # Missing data info
            if self.n_observed_ is not None:
                fully_observed = np.all(self.n_observed_ == self._N)
                if not fully_observed:
                    lines.append(f"  Missing data:     Yes (min {self.n_observed_.min()}/{self._N} vars observed)")
                else:
                    lines.append(f"  Missing data:     None")

            # Incomplete profiles info
            if hasattr(self, '_profile_lengths'):
                incomplete = [k for k, l in enumerate(self._profile_lengths) if l < T]
                if incomplete:
                    lines.append(f"  Incomplete profiles: {incomplete}")

            # Weight summary
            mean_weights = self.beta_historical_.mean(axis=1)
            lines.append(f"\n  Mean historical weights:")
            for k in range(K):
                bar = "█" * int(mean_weights[k] * 40)
                lines.append(f"    Profile {k}: {mean_weights[k]:.3f} {bar}")

            if self.beta_forecast_ is not None:
                H = self.beta_forecast_.shape[1]
                lines.append(f"\n  Forecast horizon: {H}")
                mean_future = self.beta_forecast_.mean(axis=1)
                lines.append(f"  Mean forecasted weights:")
                for k in range(K):
                    bar = "█" * int(mean_future[k] * 40)
                    lines.append(f"    Profile {k}: {mean_future[k]:.3f} {bar}")

            # Uncertainty info
            if self.prediction_ci_ is not None:
                ci_width = self.prediction_ci_["upper"] - self.prediction_ci_["lower"]
                lines.append(f"\n  Uncertainty (bootstrap):")
                lines.append(f"    Mean CI width: {ci_width.mean():.4f}")
                lines.append(f"    Max CI width:  {ci_width.max():.4f}")
        else:
            lines.append("  Status: Not fitted yet. Call fit() first.")

        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"PatientTrajectoryPredictor("
            f"forecast_method='{self.forecast_method}', "
            f"normalize_weights={self.normalize_weights})"
        )


# ======================================================================
# DEMO / USAGE EXAMPLE
# ======================================================================

if __name__ == "__main__":
    np.random.seed(42)

    # ── Simulate data ──
    N = 5    # 5 clinical variables
    T = 10   # 10 historical time steps
    H = 5    # Predict 5 future steps
    K = 3    # 3 reference profiles

    # Create reference profiles with distinct trends
    # Profile 0: increasing trend
    # Profile 1: decreasing trend
    # Profile 2: stable with noise
    time_axis = np.linspace(0, 1, T + H)

    X_profiles = []
    for k in range(K):
        X_k = np.zeros((N, T + H))
        for n in range(N):
            if k == 0:
                X_k[n, :] = 2 * time_axis + np.random.normal(0, 0.1, T + H)
            elif k == 1:
                X_k[n, :] = 3 - 2 * time_axis + np.random.normal(0, 0.1, T + H)
            else:
                X_k[n, :] = 1.5 + np.random.normal(0, 0.2, T + H)
        X_profiles.append(np.maximum(X_k, 0))  # Keep non-negative

    # Target patient: a mix of profiles 0 (60%) and 1 (40%)
    true_weights = np.array([0.6, 0.4, 0.0])
    A = np.zeros((N, T))
    for t in range(T):
        M_t = np.column_stack([X_k[:, t] for X_k in X_profiles])
        A[:, t] = M_t @ true_weights + np.random.normal(0, 0.05, N)
    A = np.maximum(A, 0)

    # ── Run the predictor ──
    predictor = PatientTrajectoryPredictor(
        normalize_weights=True,
        forecast_method="linear",
    )

    # Fit + Predict
    A_hat = predictor.fit_predict(A, X_profiles, H=H)

    # ── Results ──
    print(predictor.summary())

    errors = predictor.reconstruction_error(A)
    print(f"\nHistorical reconstruction:")
    print(f"  Mean RMSE: {errors['rmse_mean']:.4f}")
    print(f"  R²:        {errors['r_squared']:.4f}")

    print(f"\nDominant profile (last step): {predictor.get_dominant_profile('last')}")
    print(f"Dominant profile (mean):      {predictor.get_dominant_profile('mean')}")

    full = predictor.get_full_trajectory(A)
    print(f"\nFull trajectory shape: {full.shape}  (N={N}, T+H={T + H})")

    # ── Quick visualization ──
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Plot 1: Variable 0 trajectory
        ax = axes[0, 0]
        ax.plot(range(T), A[0, :], "bo-", label="Historical (actual)", markersize=4)
        ax.plot(
            range(T, T + H), A_hat[0, :], "rs--", label="Predicted", markersize=4
        )
        # True future (from weighted profiles)
        true_future = np.zeros(H)
        for h in range(H):
            M_f = np.column_stack([X_k[:, T + h] for X_k in X_profiles])
            true_future[h] = (M_f @ true_weights)[0]
        ax.plot(
            range(T, T + H), true_future, "g^:", label="True future", markersize=4
        )
        ax.axvline(T - 0.5, color="gray", linestyle="--", alpha=0.5)
        ax.set_title("Variable 0: Trajectory")
        ax.set_xlabel("Time")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Plot 2: Coefficient evolution
        ax = axes[0, 1]
        for k in range(K):
            ax.plot(
                range(T),
                predictor.beta_historical_[k, :],
                "o-",
                label=f"Profile {k} (hist)",
                markersize=3,
            )
            ax.plot(
                range(T, T + H),
                predictor.beta_forecast_[k, :],
                "s--",
                markersize=3,
            )
        ax.axvline(T - 0.5, color="gray", linestyle="--", alpha=0.5)
        ax.set_title("Coefficients β over time")
        ax.set_xlabel("Time")
        ax.set_ylabel("Weight")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Plot 3: Reconstruction error
        ax = axes[1, 0]
        ax.bar(range(T), errors["rmse_per_step"], color="steelblue", alpha=0.7)
        ax.axhline(
            errors["rmse_mean"], color="red", linestyle="--", label=f"Mean RMSE"
        )
        ax.set_title(f"Reconstruction RMSE (R²={errors['r_squared']:.3f})")
        ax.set_xlabel("Time step")
        ax.set_ylabel("RMSE")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Plot 4: Weight composition (stacked area)
        ax = axes[1, 1]
        all_beta = np.hstack(
            [predictor.beta_historical_, predictor.beta_forecast_]
        )
        ax.stackplot(
            range(T + H),
            all_beta,
            labels=[f"Profile {k}" for k in range(K)],
            alpha=0.7,
        )
        ax.axvline(T - 0.5, color="black", linestyle="--", alpha=0.5)
        ax.set_title("Weight composition (stacked)")
        ax.set_xlabel("Time")
        ax.set_ylabel("Weight")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)

        plt.suptitle("PatientTrajectoryPredictor — Demo", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig("trajectory_predictor_demo.png", dpi=150, bbox_inches="tight")
        plt.show()
        print("\nPlot saved to trajectory_predictor_demo.png")

    except ImportError:
        print("matplotlib not installed — skipping plots.")
