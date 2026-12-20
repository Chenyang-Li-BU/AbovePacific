import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =============================
# Adjustable parameters
# =============================

file_path = r"/Users/chenyangli/Desktop/AbovePacificOcean/data/segments_filtered.csv"

altitude_threshold = 500
altitude_column = "alt_1"

flight_columns = ["date", "callsign", "registration"]

# =============================
# 1. Read surveillance data
# =============================

df = pd.read_csv(file_path, dtype={"time": str})

df["date"] = pd.to_datetime(
    df["date"],
    format="%Y-%m-%d"
)

df[altitude_column] = pd.to_numeric(
    df[altitude_column],
    errors="coerce"
)

df = df.dropna(subset=flight_columns + [altitude_column])

print("Total surveillance points:", len(df))

# =============================
# 2. Sort observations
# =============================

df = df.sort_values(
    flight_columns + ["time", "seconds_1"]
).reset_index(drop=True)

# =============================
# 3. Calculate altitude difference
# =============================

df["altitude_change"] = (
    df.groupby(flight_columns)[altitude_column]
    .diff()
)

df["absolute_altitude_change"] = (
    df["altitude_change"].abs()
)

# =============================
# 4. Detect significant changes
# =============================

df["significant_change"] = (
    df["absolute_altitude_change"] > altitude_threshold
)

df["climb"] = (
    df["altitude_change"] > altitude_threshold
)

df["descent"] = (
    df["altitude_change"] < -altitude_threshold
)

# =============================
# 5. Identify change direction
# =============================

df["change_direction"] = np.select(
    [df["climb"], df["descent"]],
    [1, -1],
    default=0
)

# Previous observation's direction
df["previous_direction"] = (
    df.groupby(flight_columns)["change_direction"]
    .shift()
    .fillna(0)
)

# Count the beginning of each distinct event
df["new_event"] = (
    (df["change_direction"] != 0) &
    (df["change_direction"] != df["previous_direction"])
)

df["new_climb_event"] = (
    df["new_event"] & df["climb"]
)

df["new_descent_event"] = (
    df["new_event"] & df["descent"]
)

# =============================
# 6. Generate per-flight summary
# =============================

flight_summary = (
    df.groupby(flight_columns)
    .agg(
        point_count=(altitude_column, "size"),
        change_points=("significant_change", "sum"),
        climb_points=("climb", "sum"),
        descent_points=("descent", "sum"),
        altitude_events=("new_event", "sum"),
        climb_events=("new_climb_event", "sum"),
        descent_events=("new_descent_event", "sum"),
        max_altitude=(altitude_column, "max"),
        min_altitude=(altitude_column, "min")
    )
    .reset_index()
)

flight_summary["altitude_range"] = (
    flight_summary["max_altitude"] -
    flight_summary["min_altitude"]
)

# =============================
# 7. Output statistical summary
# =============================

total_flights = len(flight_summary)

changed_flights = (
    flight_summary["change_points"] > 0
).sum()

print("\n===== Altitude Change Summary =====")

print("Altitude threshold:", altitude_threshold, "ft")
print("Total flights:", total_flights)
print("Flights with altitude changes:", changed_flights)
print("Flights without altitude changes:",
      total_flights - changed_flights)

if total_flights > 0:
    print("Percentage of flights with changes:",
          round(changed_flights / total_flights * 100, 2),
          "%")

print("\nTotal altitude-change points:",
      flight_summary["change_points"].sum())

print("Total climb points:",
      flight_summary["climb_points"].sum())

print("Total descent points:",
      flight_summary["descent_points"].sum())

print("\nTotal distinct altitude-change events:",
      flight_summary["altitude_events"].sum())

print("Total climb events:",
      flight_summary["climb_events"].sum())

print("Total descent events:",
      flight_summary["descent_events"].sum())

print("\nMean change points per flight:",
      flight_summary["change_points"].mean())

print("Median change points per flight:",
      flight_summary["change_points"].median())


# =============================
# 8. Save results
# =============================

flight_summary.to_csv(
    "/Users/chenyangli/Desktop/AbovePacificOcean/data/R220_altitude_summary.csv",
    index=False
)

df[df["significant_change"]].to_csv(
    "/Users/chenyangli/Desktop/AbovePacificOcean/data/R220_altitude_change_points.csv",
    index=False
)

import matplotlib.pyplot as plt

from matplotlib.colors import LogNorm

plt.figure(figsize=(10, 6))

plt.hist2d(
    flight_summary["point_count"],
    flight_summary["change_points"],
    bins=[
        np.arange(4.5, 51, 1),
        np.arange(-0.5, 21, 1)
    ],
    cmap="viridis",
    norm=LogNorm()
)

plt.colorbar(label="Number of flights")

plt.xlabel("Total surveillance points")
plt.ylabel("Number of altitude-change points")
plt.title("Relationship Between Reporting and Altitude Changes")

from matplotlib.ticker import MaxNLocator

ax = plt.gca()
ax.yaxis.set_major_locator(MaxNLocator(integer=True))
ax.xaxis.set_major_locator(MaxNLocator(integer=True))
plt.show()
