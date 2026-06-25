import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("outputs/plots", exist_ok=True)

df = pd.read_csv("data/scored_telemetry.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])

site_data = df[df["site_id"] == "site_00"].copy()

plt.figure(figsize=(14, 6))
plt.plot(
    site_data["timestamp"],
    site_data["signal_quality"],
    label="Signal Quality"
)

alerts = site_data[site_data["alert"] == True]

plt.scatter(
    alerts["timestamp"],
    alerts["signal_quality"],
    label="Detected Alerts",
    s=20
)

plt.title("Site 00: Signal Quality and Detected Alerts")
plt.xlabel("Timestamp")
plt.ylabel("Signal Quality")
plt.legend()
plt.tight_layout()

plt.savefig("outputs/plots/site00_alerts.png", dpi=150)
plt.close()

print("Plot created: outputs/plots/site00_alerts.png")