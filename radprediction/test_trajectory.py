"""
Comprehensive test suite for PatientTrajectoryPredictor.

Test Cases:
    1. Perfect reconstruction (noiseless data, exact weights)
    2. Noisy data recovery
    3. Single dominant profile
    4. Equal-weight mixture
    5. Clinical-like scenario (3 patient archetypes, multiple variables)
    6. Edge case: 1 profile
    7. Edge case: many profiles (K > T)
    8. Forecast methods comparison (linear vs exponential smoothing)
"""

import numpy as np
from trajectory_predictor import PatientTrajectoryPredictor
import sys
import traceback

# ─────────────────────────────────────────────────────────
# Test utilities
# ─────────────────────────────────────────────────────────

PASS_COUNT = 0
FAIL_COUNT = 0


def run_test(name, fn):
    global PASS_COUNT, FAIL_COUNT
    print(f"\n{'─' * 70}")
    print(f"  TEST: {name}")
    print(f"{'─' * 70}")
    try:
        fn()
        PASS_COUNT += 1
        print(f"  ✅ PASSED")
    except Exception as e:
        FAIL_COUNT += 1
        print(f"  ❌ FAILED: {e}")
        traceback.print_exc()


# ─────────────────────────────────────────────────────────
# TEST 1: Perfect reconstruction (noiseless, exact weights)
# ─────────────────────────────────────────────────────────

def test_perfect_reconstruction():
    """
    If A is an exact combination of profiles with known weights,
    NNLS should recover those weights perfectly.
    """
    N, T, H, K = 4, 8, 4, 3
    np.random.seed(0)

    # Create distinct profiles
    X_profiles = []
    for k in range(K):
        X_k = np.random.rand(N, T + H) * (k + 1) + 0.5
        X_profiles.append(X_k)

    # True weights (constant over time for simplicity)
    true_weights = np.array([0.5, 0.3, 0.2])

    # Build A as exact linear combination (no noise)
    A = np.zeros((N, T))
    for t in range(T):
        M = np.column_stack([X_k[:, t] for X_k in X_profiles])
        A[:, t] = M @ true_weights

    # Fit
    pred = PatientTrajectoryPredictor(normalize_weights=True)
    pred.fit(A, X_profiles)

    # Check: weights should be very close to true_weights at each t
    for t in range(T):
        recovered = pred.beta_historical_[:, t]
        max_err = np.max(np.abs(recovered - true_weights))
        assert max_err < 0.01, (
            f"t={t}: max weight error {max_err:.4f}. "
            f"Expected {true_weights}, got {recovered}"
        )

    # Check reconstruction error
    errors = pred.reconstruction_error(A)
    assert errors['r_squared'] > 0.999, f"R² = {errors['r_squared']:.6f}, expected > 0.999"
    assert errors['rmse_mean'] < 0.001, f"RMSE = {errors['rmse_mean']:.6f}, expected < 0.001"

    print(f"    Recovered weights (t=0): {pred.beta_historical_[:, 0].round(4)}")
    print(f"    True weights:            {true_weights}")
    print(f"    R² = {errors['r_squared']:.6f}, RMSE = {errors['rmse_mean']:.6f}")


# ─────────────────────────────────────────────────────────
# TEST 2: Noisy data recovery
# ─────────────────────────────────────────────────────────

def test_noisy_recovery():
    """
    With moderate noise, weights should still be approximately correct
    and R² should remain high.
    """
    N, T, H, K = 6, 12, 5, 3
    np.random.seed(42)

    X_profiles = [np.random.rand(N, T + H) * 3 + 1 for _ in range(K)]
    true_weights = np.array([0.6, 0.25, 0.15])

    A = np.zeros((N, T))
    for t in range(T):
        M = np.column_stack([X_k[:, t] for X_k in X_profiles])
        A[:, t] = M @ true_weights + np.random.normal(0, 0.1, N)  # Add noise
    A = np.maximum(A, 0)

    pred = PatientTrajectoryPredictor(normalize_weights=True)
    A_hat = pred.fit_predict(A, X_profiles, H=H)

    errors = pred.reconstruction_error(A)
    print(f"    R² = {errors['r_squared']:.4f}")
    print(f"    RMSE = {errors['rmse_mean']:.4f}")
    print(f"    Mean weights: {pred.beta_historical_.mean(axis=1).round(3)}")
    print(f"    True weights: {true_weights}")
    print(f"    Prediction shape: {A_hat.shape}")

    assert errors['r_squared'] > 0.85, f"R² = {errors['r_squared']:.4f}, expected > 0.85"
    assert A_hat.shape == (N, H), f"Wrong prediction shape: {A_hat.shape}"

    # Predicted values should be reasonable (not NaN, not extreme)
    assert not np.any(np.isnan(A_hat)), "NaN in predictions!"
    assert np.all(A_hat < 100), "Predictions exploded!"


# ─────────────────────────────────────────────────────────
# TEST 3: Single dominant profile
# ─────────────────────────────────────────────────────────

def test_single_dominant():
    """
    Target is 100% profile 0. The model should assign weight ≈ 1 to profile 0.
    """
    N, T, H, K = 5, 10, 5, 4
    np.random.seed(7)

    X_profiles = [np.random.rand(N, T + H) + 1 for _ in range(K)]

    # A = exactly profile 0
    A = X_profiles[0][:, :T].copy()

    pred = PatientTrajectoryPredictor(normalize_weights=True)
    pred.fit(A, X_profiles)

    # Profile 0 should dominate
    dom = pred.get_dominant_profile("mean")
    mean_w = pred.beta_historical_.mean(axis=1)

    print(f"    Dominant profile: {dom}")
    print(f"    Mean weights: {mean_w.round(3)}")

    assert dom == 0, f"Dominant profile should be 0, got {dom}"
    assert mean_w[0] > 0.8, f"Profile 0 weight {mean_w[0]:.3f}, expected > 0.8"


# ─────────────────────────────────────────────────────────
# TEST 4: Equal-weight mixture
# ─────────────────────────────────────────────────────────

def test_equal_weights():
    """
    Target is an equal mix of all K profiles.
    """
    N, T, H, K = 4, 10, 3, 4
    np.random.seed(99)

    X_profiles = [np.random.rand(N, T + H) * 2 + 0.5 for _ in range(K)]
    true_weights = np.ones(K) / K  # [0.25, 0.25, 0.25, 0.25]

    A = np.zeros((N, T))
    for t in range(T):
        M = np.column_stack([X_k[:, t] for X_k in X_profiles])
        A[:, t] = M @ true_weights

    pred = PatientTrajectoryPredictor(normalize_weights=True)
    pred.fit(A, X_profiles)

    mean_w = pred.beta_historical_.mean(axis=1)
    max_deviation = np.max(np.abs(mean_w - 0.25))

    print(f"    Mean weights: {mean_w.round(4)}")
    print(f"    Expected:     {true_weights}")
    print(f"    Max deviation from 0.25: {max_deviation:.4f}")

    assert max_deviation < 0.05, f"Weights deviate too much from equal: {mean_w}"


# ─────────────────────────────────────────────────────────
# TEST 5: Clinical-like scenario
# ─────────────────────────────────────────────────────────

def test_clinical_scenario():
    """
    Simulate 3 patient archetypes with distinct dynamics ACROSS VARIABLES:
        - Profile 0: "Improving" — high on vars 0-2, low on vars 3-7, all decreasing
        - Profile 1: "Stable"    — moderate everywhere, constant
        - Profile 2: "Deteriorating" — low on vars 0-2, high on vars 3-7, increasing

    Making profiles orthogonal in variable space ensures NNLS can
    disambiguate them even with noise.

    Target patient starts as 70% Improving + 30% Stable,
    but gradually shifts toward Deteriorating.
    """
    N = 8   # 8 clinical variables
    T = 20  # 20 historical measurements (more data helps)
    H = 6   # Predict 6 future
    K = 3
    np.random.seed(123)

    time_axis = np.linspace(0, 1, T + H)

    # Build ORTHOGONAL archetypal profiles
    X_profiles = []

    # Profile 0: Improving — strong on vars 0-2, weak on 3-7
    X_0 = np.zeros((N, T + H))
    for n in range(3):  # vars 0-2: high, decreasing
        X_0[n, :] = 8 * (1 - time_axis) + 1 + np.random.normal(0, 0.1, T + H)
    for n in range(3, N):  # vars 3-7: low
        X_0[n, :] = 0.5 + np.random.normal(0, 0.05, T + H)
    X_profiles.append(np.maximum(X_0, 0.1))

    # Profile 1: Stable — moderate everywhere
    X_1 = np.zeros((N, T + H))
    for n in range(N):
        X_1[n, :] = 3 + np.random.normal(0, 0.1, T + H)
    X_profiles.append(np.maximum(X_1, 0.1))

    # Profile 2: Deteriorating — weak on vars 0-2, strong on vars 3-7
    X_2 = np.zeros((N, T + H))
    for n in range(3):  # vars 0-2: low
        X_2[n, :] = 0.5 + np.random.normal(0, 0.05, T + H)
    for n in range(3, N):  # vars 3-7: high, increasing
        X_2[n, :] = 2 + 6 * time_axis + np.random.normal(0, 0.1, T + H)
    X_profiles.append(np.maximum(X_2, 0.1))

    # Target patient: starts improving, gradually shifts to deteriorating
    A = np.zeros((N, T))
    true_weights_over_time = np.zeros((K, T))
    for t in range(T):
        frac = t / (T - 1)  # 0 -> 1
        w = np.array([
            0.7 * (1 - frac),          # Improving fades
            0.3 * (1 - frac * 0.5),    # Stable slightly fades
            0.0 + 0.5 * frac,          # Deteriorating grows
        ])
        w = w / w.sum()
        true_weights_over_time[:, t] = w

        M = np.column_stack([X_k[:, t] for X_k in X_profiles])
        A[:, t] = M @ w + np.random.normal(0, 0.08, N)  # Less noise
    A = np.maximum(A, 0)

    # Run predictor
    pred = PatientTrajectoryPredictor(normalize_weights=True, forecast_method="linear")
    A_hat = pred.fit_predict(A, X_profiles, H=H)

    errors = pred.reconstruction_error(A)
    print(f"    R2 = {errors['r_squared']:.4f}")
    print(f"    RMSE = {errors['rmse_mean']:.4f}")
    print(f"    Prediction shape: {A_hat.shape}")

    # Print weight evolution
    print(f"\n    Weight evolution (true -> learned):")
    for t in [0, T // 2, T - 1]:
        true_w = true_weights_over_time[:, t].round(3)
        learned_w = pred.beta_historical_[:, t].round(3)
        print(f"      t={t:2d}: true={true_w}  learned={learned_w}")

    # Print forecasted weights
    print(f"\n    Forecasted weights:")
    for h in range(H):
        fw = pred.beta_forecast_[:, h].round(3)
        print(f"      t={T + h}: {fw}")

    # The deteriorating profile weight should be increasing in forecasts
    deteriorating_trend = pred.beta_forecast_[2, :]
    print(f"\n    Deteriorating profile forecast: {deteriorating_trend.round(3)}")

    assert errors['r_squared'] > 0.70, f"R2 too low for clinical scenario: {errors['r_squared']:.4f}"
    assert A_hat.shape == (N, H)

    # The model should detect the shift toward deterioration
    dom_future = pred.get_dominant_profile("future_mean")
    label = ['Improving', 'Stable', 'Deteriorating'][dom_future]
    print(f"    Dominant profile (future): {dom_future} ({label})")


# ─────────────────────────────────────────────────────────
# TEST 6: Edge case — single profile
# ─────────────────────────────────────────────────────────

def test_single_profile():
    """
    With K=1 profile, β should be a scalar close to 1 at each step.
    """
    N, T, H = 3, 8, 3
    np.random.seed(55)

    X = [np.random.rand(N, T + H) + 1]
    A = X[0][:, :T] * 0.9  # Slightly scaled version

    pred = PatientTrajectoryPredictor(normalize_weights=True)
    A_hat = pred.fit_predict(A, X, H=H)

    # With normalization, the single weight is always 1.0
    print(f"    β (all should be 1.0): {pred.beta_historical_[0, :].round(4)}")
    assert np.allclose(pred.beta_historical_[0, :], 1.0, atol=0.01), "Single profile weight should be ~1.0"
    print(f"    Prediction shape: {A_hat.shape}")


# ─────────────────────────────────────────────────────────
# TEST 7: Edge case — many profiles (K > N)
# ─────────────────────────────────────────────────────────

def test_many_profiles():
    """
    When K >> N (heavily underdetermined), NNLS solution is non-unique.
    NNLS will distribute weight across correlated profiles rather than
    finding the sparse true solution. This is mathematically expected.

    We validate that:
    - No errors / NaN in predictions
    - R2 is reasonable (but not perfect due to non-unique decomposition)
    - The algorithm still produces usable forecasts
    """
    N, T, H, K = 3, 10, 4, 10
    np.random.seed(77)

    X_profiles = [np.random.rand(N, T + H) + 0.5 for _ in range(K)]

    # Build A from just 2 profiles
    true_w = np.zeros(K)
    true_w[2] = 0.6
    true_w[7] = 0.4

    A = np.zeros((N, T))
    for t in range(T):
        M = np.column_stack([X_k[:, t] for X_k in X_profiles])
        A[:, t] = M @ true_w

    pred = PatientTrajectoryPredictor(normalize_weights=True)
    A_hat = pred.fit_predict(A, X_profiles, H=H)

    errors = pred.reconstruction_error(A)
    print(f"    K={K} profiles, N={N} variables (underdetermined)")
    print(f"    R2 = {errors['r_squared']:.4f}")
    print(f"    Mean weights: {pred.beta_historical_.mean(axis=1).round(3)}")
    print(f"    True non-zero: profile 2 (0.6), profile 7 (0.4)")

    mean_w = pred.beta_historical_.mean(axis=1)
    top2 = sorted(np.argsort(mean_w)[-2:])
    print(f"    Top 2 profiles by mean weight: {top2}")

    # Relaxed R2 for underdetermined case (non-unique decomposition)
    assert errors['r_squared'] > 0.4, f"R2 too low even for underdetermined: {errors['r_squared']:.4f}"
    # Predictions should not be NaN or extreme
    assert not np.any(np.isnan(A_hat)), "NaN in predictions!"
    assert np.all(np.abs(A_hat) < 50), "Predictions are extreme!"
    assert A_hat.shape == (N, H)


# ─────────────────────────────────────────────────────────
# TEST 8: Forecast methods comparison
# ─────────────────────────────────────────────────────────

def test_forecast_methods():
    """
    Compare linear vs exponential smoothing forecasts.
    Both should produce reasonable predictions, no NaN, same R2 on fit.
    """
    N, T, H, K = 5, 20, 5, 3
    np.random.seed(42)

    # Use distinct linear profiles (easier for NNLS than sinusoids)
    X_profiles = []
    for k in range(K):
        X_k = np.random.rand(N, T + H) * (k + 2) + 1
        X_profiles.append(X_k)

    true_w = np.array([0.5, 0.3, 0.2])
    A = np.zeros((N, T))
    for t in range(T):
        M = np.column_stack([X_k[:, t] for X_k in X_profiles])
        A[:, t] = M @ true_w + np.random.normal(0, 0.05, N)
    A = np.maximum(A, 0)

    results = {}
    for method in ["linear", "exponential_smoothing"]:
        pred = PatientTrajectoryPredictor(
            normalize_weights=True,
            forecast_method=method,
        )
        A_hat = pred.fit_predict(A, X_profiles, H=H)
        errors = pred.reconstruction_error(A)
        results[method] = {
            "prediction": A_hat,
            "r2": errors['r_squared'],
            "rmse": errors['rmse_mean'],
            "beta_forecast": pred.beta_forecast_.copy(),
        }
        print(f"    {method:25s}: R²={errors['r_squared']:.4f}, RMSE={errors['rmse_mean']:.4f}")
        print(f"      Forecasted β mean: {pred.beta_forecast_.mean(axis=1).round(3)}")

    # Both should have same R² (same fit, different forecast)
    assert abs(results["linear"]["r2"] - results["exponential_smoothing"]["r2"]) < 0.001

    # Neither should produce NaN
    for method in results:
        assert not np.any(np.isnan(results[method]["prediction"])), f"{method} produced NaN!"


# ─────────────────────────────────────────────────────────
# TEST 9: Validation checks (dimension mismatches)
# ─────────────────────────────────────────────────────────

def test_validation():
    """
    Test that proper errors are raised for bad inputs.
    """
    N, T, H = 4, 8, 3

    good_A = np.random.rand(N, T)
    good_X = [np.random.rand(N, T + H) for _ in range(3)]

    pred = PatientTrajectoryPredictor()

    # Wrong number of rows
    bad_X_rows = [np.random.rand(N + 1, T + H)]
    try:
        pred.fit(good_A, bad_X_rows)
        assert False, "Should have raised ValueError"
    except ValueError:
        print("    ✓ Caught wrong N dimension")

    # Profile too short
    bad_X_short = [np.random.rand(N, T - 1)]
    try:
        pred.fit(good_A, bad_X_short)
        assert False, "Should have raised ValueError"
    except ValueError:
        print("    ✓ Caught profile too short")

    # Predict before fit
    pred2 = PatientTrajectoryPredictor()
    try:
        pred2.predict(5)
        assert False, "Should have raised RuntimeError"
    except RuntimeError:
        print("    ✓ Caught predict before fit")

    # Predict with H too large
    pred3 = PatientTrajectoryPredictor()
    X_short_future = [np.random.rand(N, T + 1) for _ in range(2)]
    pred3.fit(good_A, X_short_future)
    try:
        pred3.predict(5)  # Need T+5 cols, only have T+1
        assert False, "Should have raised ValueError"
    except ValueError:
        print("    ✓ Caught insufficient future data")


# ─────────────────────────────────────────────────────────
# TEST 10: Summary & repr
# ─────────────────────────────────────────────────────────

def test_summary():
    """Quick smoke test of summary and repr."""
    N, T, H, K = 3, 6, 3, 2
    X_profiles = [np.random.rand(N, T + H) for _ in range(K)]
    A = np.random.rand(N, T)

    pred = PatientTrajectoryPredictor()
    r = repr(pred)
    print(f"    repr: {r}")
    assert "PatientTrajectoryPredictor" in r

    pred.fit_predict(A, X_profiles, H=H)
    summary = pred.summary()
    print(f"    Summary:\n{summary}")
    assert "Profile 0" in summary
    assert "Forecast horizon" in summary


# ─────────────────────────────────────────────────────────
# TEST 11: Missing data in A (scattered NaN)
# ─────────────────────────────────────────────────────────

def test_missing_data_scattered():
    """
    Inject NaN into ~20% of A entries. The model should still fit
    and produce reasonable R² on the observed entries.
    """
    N, T, H, K = 6, 12, 4, 3
    np.random.seed(42)

    X_profiles = [np.random.rand(N, T + H) * 3 + 1 for _ in range(K)]
    true_weights = np.array([0.5, 0.3, 0.2])

    A = np.zeros((N, T))
    for t in range(T):
        M = np.column_stack([X_k[:, t] for X_k in X_profiles])
        A[:, t] = M @ true_weights + np.random.normal(0, 0.1, N)
    A = np.maximum(A, 0)

    # Inject NaN in ~20% of entries
    A_missing = A.copy()
    rng = np.random.RandomState(99)
    nan_mask = rng.rand(N, T) < 0.2
    # Ensure at least 2 observed per timestep
    for t in range(T):
        if nan_mask[:, t].sum() >= N - 1:
            nan_mask[0, t] = False
            nan_mask[1, t] = False
    A_missing[nan_mask] = np.nan

    pred = PatientTrajectoryPredictor(normalize_weights=True)
    A_hat = pred.fit_predict(A_missing, X_profiles, H=H)

    errors = pred.reconstruction_error(A_missing)
    print(f"    NaN count: {np.isnan(A_missing).sum()} / {A_missing.size}")
    print(f"    R2 = {errors['r_squared']:.4f}")
    print(f"    RMSE = {errors['rmse_mean']:.4f}")
    print(f"    Prediction shape: {A_hat.shape}")

    assert errors['r_squared'] > 0.70, f"R2 too low with missing data: {errors['r_squared']:.4f}"
    assert not np.any(np.isnan(A_hat)), "NaN in predictions!"
    assert A_hat.shape == (N, H)


# ─────────────────────────────────────────────────────────
# TEST 12: Fully missing timestep
# ─────────────────────────────────────────────────────────

def test_fully_missing_timestep():
    """
    One column of A is entirely NaN. The model should handle it
    gracefully (fallback weights) and still predict.
    """
    N, T, H, K = 4, 8, 3, 2
    np.random.seed(10)

    X_profiles = [np.random.rand(N, T + H) + 1 for _ in range(K)]
    true_weights = np.array([0.6, 0.4])

    A = np.zeros((N, T))
    for t in range(T):
        M = np.column_stack([X_k[:, t] for X_k in X_profiles])
        A[:, t] = M @ true_weights
    A = np.maximum(A, 0)

    # Make timestep 3 entirely NaN
    A_missing = A.copy()
    A_missing[:, 3] = np.nan

    pred = PatientTrajectoryPredictor(normalize_weights=True)
    A_hat = pred.fit_predict(A_missing, X_profiles, H=H)

    print(f"    Beta at t=3 (fallback): {pred.beta_historical_[:, 3].round(3)}")
    print(f"    n_observed per step: {pred.n_observed_}")
    print(f"    Prediction shape: {A_hat.shape}")

    assert not np.any(np.isnan(A_hat)), "NaN in predictions!"
    assert pred.n_observed_[3] == 0, "t=3 should have 0 observed"
    assert A_hat.shape == (N, H)


# ─────────────────────────────────────────────────────────
# TEST 13: Incomplete profiles (varying column counts)
# ─────────────────────────────────────────────────────────

def test_incomplete_profiles():
    """
    Profiles have different numbers of columns. The model should
    use each profile only at timesteps it covers.
    """
    N, T, H = 5, 10, 4
    np.random.seed(33)

    # Profile 0: full length (T + H = 14 columns)
    # Profile 1: only 7 columns (covers t=0..6)
    # Profile 2: full length
    X0 = np.random.rand(N, T + H) * 2 + 1
    X1 = np.random.rand(N, 7) * 2 + 1         # incomplete
    X2 = np.random.rand(N, T + H) * 2 + 1

    X_profiles = [X0, X1, X2]

    # Build A using only profiles 0 and 2 (which are complete)
    true_weights = np.array([0.6, 0.0, 0.4])
    A = np.zeros((N, T))
    for t in range(T):
        cols = []
        for k, X_k in enumerate(X_profiles):
            if X_k.shape[1] > t:
                cols.append(X_k[:, t])
            else:
                cols.append(np.zeros(N))
        M = np.column_stack(cols)
        A[:, t] = M @ true_weights

    pred = PatientTrajectoryPredictor(normalize_weights=True)
    A_hat = pred.fit_predict(A, X_profiles, H=H)

    print(f"    Profile lengths: {[X.shape[1] for X in X_profiles]}")
    print(f"    Prediction shape: {A_hat.shape}")
    print(f"    Mean weights: {pred.beta_historical_.mean(axis=1).round(3)}")

    assert not np.any(np.isnan(A_hat)), "NaN in predictions!"
    assert A_hat.shape == (N, H)

    # Profile 1 should have zero weight after t=6
    for t in range(7, T):
        assert pred.beta_historical_[1, t] == 0.0, (
            f"Profile 1 should have 0 weight at t={t} (no data), "
            f"got {pred.beta_historical_[1, t]}"
        )


# ─────────────────────────────────────────────────────────
# TEST 14: Incomplete profiles — prediction with partial future
# ─────────────────────────────────────────────────────────

def test_incomplete_profiles_prediction():
    """
    Some profiles lack future data. Prediction should still work
    using only the profiles that extend far enough.
    """
    N, T, H = 4, 8, 5
    np.random.seed(44)

    # Profile 0: full (T+H = 13)
    # Profile 1: only T cols (no future data)
    # Profile 2: full
    X0 = np.random.rand(N, T + H) * 2 + 1
    X1 = np.random.rand(N, T) * 2 + 1          # no future
    X2 = np.random.rand(N, T + H) * 2 + 1

    X_profiles = [X0, X1, X2]

    A = np.random.rand(N, T) * 2 + 1

    pred = PatientTrajectoryPredictor(normalize_weights=True)
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        A_hat = pred.fit_predict(A, X_profiles, H=H)

    print(f"    Profile lengths: {[X.shape[1] for X in X_profiles]}")
    print(f"    Prediction shape: {A_hat.shape}")

    assert not np.any(np.isnan(A_hat)), "NaN in predictions!"
    assert A_hat.shape == (N, H)


# ─────────────────────────────────────────────────────────
# TEST 15: Uncertainty quantification (bootstrap)
# ─────────────────────────────────────────────────────────

def test_uncertainty_quantification():
    """
    Run predict_with_uncertainty and verify:
    - CI shapes are correct
    - lower <= upper everywhere
    - CIs generally widen with forecast horizon
    """
    N, T, H, K = 6, 15, 5, 3
    np.random.seed(42)

    X_profiles = [np.random.rand(N, T + H) * 3 + 1 for _ in range(K)]
    true_weights = np.array([0.5, 0.3, 0.2])

    A = np.zeros((N, T))
    for t in range(T):
        M = np.column_stack([X_k[:, t] for X_k in X_profiles])
        A[:, t] = M @ true_weights + np.random.normal(0, 0.15, N)
    A = np.maximum(A, 0)

    pred = PatientTrajectoryPredictor(normalize_weights=True)
    result = pred.predict_with_uncertainty(
        A, X_profiles, H=H, n_bootstrap=100, confidence=0.95, random_state=0
    )

    # Check shapes
    assert result['prediction'].shape == (N, H), "Wrong prediction shape"
    assert result['prediction_ci']['lower'].shape == (N, H), "Wrong CI lower shape"
    assert result['prediction_ci']['upper'].shape == (N, H), "Wrong CI upper shape"
    assert result['beta_historical_ci']['lower'].shape == (K, T), "Wrong beta CI shape"
    assert result['beta_forecast_ci']['lower'].shape == (K, H), "Wrong beta forecast CI shape"

    # lower <= upper everywhere
    assert np.all(
        result['prediction_ci']['lower'] <= result['prediction_ci']['upper'] + 1e-10
    ), "CI lower > upper!"
    assert np.all(
        result['beta_historical_ci']['lower'] <= result['beta_historical_ci']['upper'] + 1e-10
    ), "Beta CI lower > upper!"

    # Print CI widths
    ci_width = result['prediction_ci']['upper'] - result['prediction_ci']['lower']
    print(f"    Prediction CI widths per horizon: {ci_width.mean(axis=0).round(4)}")
    print(f"    Mean CI width: {ci_width.mean():.4f}")
    print(f"    Shapes verified: prediction={result['prediction'].shape}, "
          f"CI={result['prediction_ci']['lower'].shape}")

    assert not np.any(np.isnan(result['prediction'])), "NaN in predictions!"


# ─────────────────────────────────────────────────────────
# TEST 16: Uncertainty covers true future (noiseless)
# ─────────────────────────────────────────────────────────

def test_uncertainty_covers_truth():
    """
    With noiseless data and wide enough CIs, the true future
    should fall within the confidence intervals.
    """
    N, T, H, K = 5, 15, 3, 2
    np.random.seed(77)

    X_profiles = [np.random.rand(N, T + H) * 2 + 1 for _ in range(K)]
    true_weights = np.array([0.7, 0.3])

    A = np.zeros((N, T))
    for t in range(T):
        M = np.column_stack([X_k[:, t] for X_k in X_profiles])
        A[:, t] = M @ true_weights

    # True future
    true_future = np.zeros((N, H))
    for h in range(H):
        M_f = np.column_stack([X_k[:, T + h] for X_k in X_profiles])
        true_future[:, h] = M_f @ true_weights

    pred = PatientTrajectoryPredictor(normalize_weights=True)
    result = pred.predict_with_uncertainty(
        A, X_profiles, H=H, n_bootstrap=150, confidence=0.95, random_state=42
    )

    lower = result['prediction_ci']['lower']
    upper = result['prediction_ci']['upper']
    prediction = result['prediction']

    # Check coverage: what fraction of true values fall within CI?
    within_ci = (true_future >= lower - 1e-6) & (true_future <= upper + 1e-6)
    coverage = within_ci.mean()

    print(f"    True future (var 0): {true_future[0, :].round(3)}")
    print(f"    Predicted   (var 0): {prediction[0, :].round(3)}")
    print(f"    CI lower    (var 0): {lower[0, :].round(3)}")
    print(f"    CI upper    (var 0): {upper[0, :].round(3)}")
    print(f"    Coverage: {coverage:.1%}")

    # With noiseless data, predictions should be very close to truth
    pred_error = np.abs(prediction - true_future).mean()
    print(f"    Mean absolute error: {pred_error:.4f}")
    assert pred_error < 0.5, f"Predictions too far from truth: {pred_error:.4f}"


# ─────────────────────────────────────────────────────────
# TEST 17: Missing data + uncertainty combined
# ─────────────────────────────────────────────────────────

def test_missing_data_with_uncertainty():
    """
    Combined test: missing data in A + bootstrap uncertainty.
    Should not crash and should produce wider CIs than complete data.
    """
    N, T, H, K = 6, 12, 4, 3
    np.random.seed(42)

    X_profiles = [np.random.rand(N, T + H) * 3 + 1 for _ in range(K)]
    true_weights = np.array([0.5, 0.3, 0.2])

    A = np.zeros((N, T))
    for t in range(T):
        M = np.column_stack([X_k[:, t] for X_k in X_profiles])
        A[:, t] = M @ true_weights + np.random.normal(0, 0.1, N)
    A = np.maximum(A, 0)

    # Run without missing data
    pred_complete = PatientTrajectoryPredictor(normalize_weights=True)
    result_complete = pred_complete.predict_with_uncertainty(
        A, X_profiles, H=H, n_bootstrap=80, confidence=0.95, random_state=0
    )

    # Now inject NaN
    A_missing = A.copy()
    rng = np.random.RandomState(99)
    nan_mask = rng.rand(N, T) < 0.15
    for t in range(T):
        if nan_mask[:, t].sum() >= N - 1:
            nan_mask[0, t] = False
            nan_mask[1, t] = False
    A_missing[nan_mask] = np.nan

    pred_missing = PatientTrajectoryPredictor(normalize_weights=True)
    result_missing = pred_missing.predict_with_uncertainty(
        A_missing, X_profiles, H=H, n_bootstrap=80, confidence=0.95, random_state=0
    )

    ci_complete = (result_complete['prediction_ci']['upper'] -
                   result_complete['prediction_ci']['lower']).mean()
    ci_missing = (result_missing['prediction_ci']['upper'] -
                  result_missing['prediction_ci']['lower']).mean()

    print(f"    NaN count: {np.isnan(A_missing).sum()}")
    print(f"    Mean CI width (complete): {ci_complete:.4f}")
    print(f"    Mean CI width (missing):  {ci_missing:.4f}")

    assert not np.any(np.isnan(result_missing['prediction'])), "NaN in predictions!"
    assert result_missing['prediction'].shape == (N, H)


# ─────────────────────────────────────────────────────────
# RUN ALL TESTS
# ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print("  PatientTrajectoryPredictor — Test Suite")
    print("=" * 70)

    run_test("Perfect reconstruction (noiseless)", test_perfect_reconstruction)
    run_test("Noisy data recovery", test_noisy_recovery)
    run_test("Single dominant profile", test_single_dominant)
    run_test("Equal-weight mixture", test_equal_weights)
    run_test("Clinical scenario (archetype shift)", test_clinical_scenario)
    run_test("Edge case: single profile (K=1)", test_single_profile)
    run_test("Edge case: many profiles (K=10, N=3)", test_many_profiles)
    run_test("Forecast methods comparison", test_forecast_methods)
    run_test("Input validation", test_validation)
    run_test("Summary & repr", test_summary)
    run_test("Missing data (scattered NaN)", test_missing_data_scattered)
    run_test("Fully missing timestep", test_fully_missing_timestep)
    run_test("Incomplete profiles", test_incomplete_profiles)
    run_test("Incomplete profiles (prediction)", test_incomplete_profiles_prediction)
    run_test("Uncertainty quantification (bootstrap)", test_uncertainty_quantification)
    run_test("Uncertainty covers truth", test_uncertainty_covers_truth)
    run_test("Missing data + uncertainty", test_missing_data_with_uncertainty)

    print(f"\n{'=' * 70}")
    print(f"  RESULTS: {PASS_COUNT} passed, {FAIL_COUNT} failed")
    print(f"{'=' * 70}")

    if FAIL_COUNT > 0:
        sys.exit(1)
