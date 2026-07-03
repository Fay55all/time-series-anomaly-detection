from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

Path("results").mkdir(exist_ok=True)

rng = np.random.default_rng(42)
t = np.arange(500)
signal = np.sin(t / 25) + 0.3 * np.sin(t / 7) + rng.normal(0, 0.15, len(t))
anomaly_idx = rng.choice(len(t), size=18, replace=False)
signal[anomaly_idx] += rng.normal(3, 0.6, size=len(anomaly_idx))

df = pd.DataFrame({"t": t, "value": signal})
df["rolling_mean"] = df["value"].rolling(25, min_periods=1).mean()
df["rolling_std"] = df["value"].rolling(25, min_periods=1).std().fillna(0.1)
df["z_score"] = (df["value"] - df["rolling_mean"]) / df["rolling_std"]

features = df[["value", "rolling_mean", "z_score"]].to_numpy()
detector = IsolationForest(contamination=0.04, random_state=42)
df["anomaly"] = detector.fit_predict(features) == -1
df.to_csv("results/time_series_anomalies.csv", index=False)

plt.figure(figsize=(9,4))
plt.plot(df["t"], df["value"], label="signal")
plt.scatter(df.loc[df["anomaly"], "t"], df.loc[df["anomaly"], "value"], marker="x", label="detected anomaly")
plt.title("Time Series Anomaly Detection")
plt.xlabel("time")
plt.ylabel("value")
plt.legend()
plt.tight_layout()
plt.savefig("results/time_series_anomalies.png", dpi=180)
plt.close()

print("Detected anomalies:", int(df["anomaly"].sum()))
