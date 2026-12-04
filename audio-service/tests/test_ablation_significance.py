
import pandas as pd

from scipy.stats import binomtest

from app.ml.dataset_loader import PROJECT_ROOT


evaluation_dir = (
    PROJECT_ROOT
    / "research"
    / "evaluation"
    / "ablation_v2"
)

corrected = pd.read_csv(
    evaluation_dir / "corrected_predictions.csv"
)

regressed = pd.read_csv(
    evaluation_dir / "regressed_predictions.csv"
)

improvements = len(corrected)
regressions = len(regressed)

discordant = improvements + regressions

result = binomtest(
    k=improvements,
    n=discordant,
    p=0.5,
    alternative="two-sided"
)

print("\n----- Paired Statistical Comparison -----")

print("Improvements:", improvements)
print("Regressions:", regressions)
print("Discordant predictions:", discordant)

print("Exact p-value:", result.pvalue)

alpha = 0.05

if result.pvalue < alpha:
    print("Reject null hypothesis at alpha = 0.05")
else:
    print("Insufficient evidence to reject null hypothesis")

print(
    "\nCaution: Recording-level test assumes "
    "independent paired observations. "
    "Artist clustering and repeated cross-validation "
    "experiments limit confirmatory interpretation."
)
