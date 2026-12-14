import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier

df = pd.read_csv("data/features.csv")
df = df[df["year"] >= 2010]
features = ["grid", "driver_form", "team_form"]

models = {
    "Logistic": LogisticRegression(),
    "Boosting": GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.05,
        max_depth=2, random_state=42),
}
scores = {name: [] for name in ["Grid baseline", *models]}

# Test on each of the last 3 seasons
for year in sorted(df["year"].unique())[-3:]:
    train = df[df["year"] < year]
    test = df[df["year"] == year].copy()
    scores["Grid baseline"].append(
        test[test["grid"] <= 3]["podium"].mean() * 100)
    for name, model in models.items():
        model.fit(train[features], train["podium"])
        test["prob"] = model.predict_proba(test[features])[:, 1]
        top3 = test.sort_values("prob", ascending=False).groupby("raceId").head(3)
        scores[name].append(top3["podium"].mean() * 100)

average = pd.DataFrame(scores).mean()
print(average.round(1))

average.plot(kind="bar", rot=0)
plt.ylabel("Correct podium picks (%)")
plt.title("F1 podium prediction")
plt.tight_layout()
plt.savefig("results.png")
plt.show()