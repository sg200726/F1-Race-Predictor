import pandas as pd
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("data/features.csv")
df = df[df["year"] >= 2010]
features = ["grid", "driver_form", "team_form"]

last = df["year"].max()
train = df[df["year"] < last]
test = df[df["year"] == last].copy()

model = LogisticRegression()
model.fit(train[features], train["podium"])

test["prob"] = model.predict_proba(test[features])[:, 1]
top3 = test.sort_values("prob", ascending=False).groupby("raceId").head(3)

print("Test year:", last)
print("Model accuracy on podium picks:", round(top3["podium"].mean() * 100, 1))
print("Baseline (top 3 on grid):",
      round(test[test["grid"] <= 3]["podium"].mean() * 100, 1))

# Show picks for the latest race
drivers = pd.read_csv("data/drivers.csv")
latest = test[test["date"] == test["date"].max()]
latest = latest.merge(drivers[["driverId", "surname"]], on="driverId")
print(latest.nlargest(3, "prob")[["surname", "prob", "positionOrder"]])