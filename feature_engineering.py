import pandas as pd

results = pd.read_csv("data/results.csv")
races = pd.read_csv("data/races.csv")

df = results.merge(races[["raceId", "year", "date"]], on="raceId")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values(["date", "raceId"])

# Target: 1 if top 3
df["podium"] = (df["positionOrder"] <= 3).astype(int)

# grid 0 means pit lane start, so treat it as last
df["grid"] = df["grid"].replace(0, 20)

# Driver form: average points in previous 5 entries
df["driver_form"] = df.groupby("driverId")["points"].transform(
    lambda s: s.shift(1).rolling(5, min_periods=1).mean())

# Team form: average team points in previous 5 races
team = df.groupby(["constructorId", "date", "raceId"],
                  as_index=False)["points"].sum()
team["team_form"] = team.groupby("constructorId")["points"].transform(
    lambda s: s.shift(1).rolling(5, min_periods=1).mean())
df = df.merge(team[["constructorId", "raceId", "team_form"]],
              on=["constructorId", "raceId"])

df = df.fillna({"driver_form": 0, "team_form": 0})
df.to_csv("data/features.csv", index=False)
print("Features saved!")