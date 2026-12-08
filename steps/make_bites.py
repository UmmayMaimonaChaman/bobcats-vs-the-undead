"""Writes bites.csv: 120 days of daily reported zombie bites on a 38,000-student campus, from a discrete SZR model
(susceptible -> zombie -> removed), with Poisson noise, weekend under-reporting, a Monday backlog, and 9 blank days.

    new_bites(t) = beta * S * Z / N         beta = 0.42 per day
    removed(t)   = gamma * Z                gamma = 0.20 per day   ->  R0 = beta / gamma = 2.1
"""
import numpy as np, pandas as pd

rng = np.random.default_rng(7)
N, beta, gamma, days = 38_000, 0.42, 0.20, 120
S, Z, true = N - 3.0, 3.0, []
for _ in range(days):
    new = beta * S * Z / N
    S, Z = S - new, Z + new - gamma * Z
    true.append(new)
true = np.array(true)
dates = pd.date_range("2027-01-15", periods=days, freq="D")
dow = dates.dayofweek.values                                              # Monday = 0 ... Sunday = 6
weight = np.where(dow >= 5, 0.55, 1.0)                                    # weekends: the bite office is half-staffed
backlog = np.zeros(days)
for i in range(days):
    if dow[i] == 0:                                                       # Monday: the weekend's missing reports arrive
        backlog[i] = 0.45 * true[max(i - 1, 0)] + 0.45 * true[max(i - 2, 0)]
reported = rng.poisson(true * weight + backlog).astype(object)
reported[rng.choice(days, 9, replace=False)] = ""                         # nine days nobody filed a report
pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "new_bites": reported}).to_csv("bites.csv", index=False)
print("wrote bites.csv:", days, "rows")

# ---- the answer key (what step5's check and the README quote)
df = pd.read_csv("bites.csv", parse_dates=["date"]).dropna()
raw_peak = df.loc[df.new_bites.idxmax()]
roll = df.set_index("date").new_bites.asfreq("D").interpolate().rolling(7, center=True).mean()
by_dow = df.groupby(df.date.dt.day_name()).new_bites.mean().round(1)
print(f"total reported bites: {int(df.new_bites.sum())}  (true total: {int(true.sum())})")
print(f"raw busiest day: {raw_peak.date.date()} ({int(raw_peak.new_bites)})   7-day-average peak: {roll.idxmax().date()} ({roll.max():.0f}/day)   true peak: {dates[true.argmax()].date()}")
print("mean bites by weekday:", by_dow.to_dict())
print(f"blank days: {9}; R0 used to make the data: {beta / gamma:.1f}")
