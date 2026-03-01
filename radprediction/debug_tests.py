"""Run all tests, capture results cleanly."""
import numpy as np
import sys
import warnings
import os
warnings.filterwarnings("ignore")
os.environ["PYTHONIOENCODING"] = "utf-8"

sys.path.insert(0, '.')

# Import the test module
import test_trajectory as tt

# Patch print to handle unicode
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

tt.PASS_COUNT = 0
tt.FAIL_COUNT = 0

tests = [
    ("1. Perfect reconstruction", tt.test_perfect_reconstruction),
    ("2. Noisy recovery", tt.test_noisy_recovery),
    ("3. Single dominant", tt.test_single_dominant),
    ("4. Equal weights", tt.test_equal_weights),
    ("5. Clinical scenario", tt.test_clinical_scenario),
    ("6. Single profile K=1", tt.test_single_profile),
    ("7. Many profiles K=10", tt.test_many_profiles),
    ("8. Forecast methods", tt.test_forecast_methods),
    ("9. Validation", tt.test_validation),
    ("10. Summary", tt.test_summary),
]

results = []
for name, fn in tests:
    try:
        fn()
        results.append((name, "PASS"))
    except Exception as e:
        results.append((name, f"FAIL: {e}"))

print("\n" + "=" * 60)
print("FINAL RESULTS")
print("=" * 60)
passed = sum(1 for _, s in results if s == "PASS")
failed = sum(1 for _, s in results if s != "PASS")
for name, status in results:
    icon = "OK" if status == "PASS" else "XX"
    print(f"  [{icon}] {name}: {status}")
print(f"\n  Total: {passed} passed, {failed} failed")
