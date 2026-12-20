import pandas as pd
import numpy as np


file_path = r"/Users/chenyangli/Desktop/data/DLCS20242025.txt"


# Adjustable parameters
scan_days = None
chunk_size = 100000
tolerance = 10
min_points = 5


# Waypoints in route order as (latitude, longitude).
routes = {
    "R220": [
        (49.7100, 159.3467),  # NIPPI
        (46.2167, 153.0033),  # NOGAL
        (42.3911, 147.4758),  # NUBDA
    ],
    "M523": [
        (49.3564, 159.6856),  # HARKI
        (45.8744, 153.3639),  # IGPAK
        (42.0661, 147.8486),  # ISMAV
    ],
    "R580": [
        (48.9950, 160.0117),  # OMOTO
        (45.5309, 153.7200),  # OPULO
        (41.7395, 148.2174),  # ONEMU
    ],
    "A590": [
        (48.2790, 160.6813),  # PASRO
        (44.8577, 154.4167),  # PUGAL
        (41.0846, 148.9424),  # POXED
    ],
}

segments = [
    (start, end)
    for waypoints in routes.values()
    for start, end in zip(waypoints, waypoints[1:])
]


#decide whether the point is within the route
def on_route_segment(lat, lon, start, end, tolerance=10):

    R = 3440.065  # Earth radius in nautical miles

    lat = np.radians(lat)
    lon = np.radians(lon)

    lat1, lon1 = np.radians(start)
    lat2, lon2 = np.radians(end)

    # Angular distance between two positions
    def distance(a, b, c, d):
        h = (
            np.sin((c - a) / 2) ** 2
            + np.cos(a) * np.cos(c)
            * np.sin((d - b) / 2) ** 2
        )
        return 2 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))

    # Bearing between two positions
    def bearing(a, b, c, d):
        return np.arctan2(
            np.sin(d - b) * np.cos(c),
            np.cos(a) * np.sin(c)
            - np.sin(a) * np.cos(c) * np.cos(d - b)
        )

    d13 = distance(lat1, lon1, lat, lon)

    theta13 = bearing(lat1, lon1, lat, lon)
    theta12 = bearing(lat1, lon1, lat2, lon2)

    # Cross-track distance
    xtd = R * np.arcsin(np.clip(
        np.sin(d13) * np.sin(theta13 - theta12),
        -1, 1
    ))

    # Along-track distance
    atd = R * np.arctan2(
        np.sin(d13) * np.cos(theta13 - theta12),
        np.cos(d13)
    )

    # Total length of the route segment
    segment_length = R * distance(
        lat1, lon1, lat2, lon2
    )

    # Allow for floating-point rounding at the segment endpoints.
    endpoint_margin = 1e-9  # nautical miles
    return (
        (np.abs(xtd) <= tolerance) &
        (atd >= -endpoint_margin) &
        (atd <= segment_length + endpoint_margin)
    )




usecols = [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15]

column_names = [
    "date",
    "time",
    "callsign",
    "registration",
    "seconds_1",
    "lon_1",
    "lat_1",
    "alt_1",
    "seconds_2",
    "lon_2",
    "lat_2",
    "alt_2"
]

# Read data in chunks
filtered_chunks = []

start_date = None
last_date = None
scanned_dates = set()

total_scanned_rows = 0
total_filtered_rows = 0

for i, chunk in enumerate(pd.read_csv(
    file_path,
    sep=r"\s+",
    header=None,
    usecols=usecols,
    chunksize=chunk_size
)):

    chunk.columns = column_names

    # Convert date format
    chunk["date"] = pd.to_datetime(
        chunk["date"].astype(str),
        format="%y-%m-%d"
    ).dt.normalize()

    # Determine starting date
    if start_date is None:
        start_date = chunk["date"].iloc[0]

    # Check scanning period
    stop_scanning = False

    if scan_days is not None:

        end_date = start_date + pd.Timedelta(
            days=scan_days - 1
        )

        if chunk["date"].max() > end_date:
            stop_scanning = True

        chunk = chunk[
            chunk["date"].between(start_date, end_date)
        ]

    if not chunk.empty:

        # Record scanning statistics
        total_scanned_rows += len(chunk)
        scanned_dates.update(chunk["date"].unique())

        last_date = chunk["date"].max()

        # Combine the segment masks so each source row is kept at most once.
        lat = chunk["lat_1"].to_numpy()
        lon = chunk["lon_1"].to_numpy()
        in_corridor = np.zeros(len(chunk), dtype=bool)
        for start, end in segments:
            in_corridor |= on_route_segment(lat, lon, start, end, tolerance)
        filtered = chunk.loc[in_corridor].copy()

        total_filtered_rows += len(filtered)

        if not filtered.empty:
            filtered_chunks.append(filtered)

    # Display scanning progress
    print(
        f"Chunk {i + 1} | "
        f"Date: {last_date} | "
        f"Scanned: {total_scanned_rows:,} | "
        f"Matched: {total_filtered_rows:,}",
        end="\r",
        flush=True
    )

    if stop_scanning:
        break

print("\nScanning completed.")

# Combine only the filtered surveillance points
if filtered_chunks:
    filtered_df = pd.concat(
        filtered_chunks,
        ignore_index=True
    )
else:
    filtered_df = pd.DataFrame(columns=column_names)



#find all points within the range 
flight_columns = [
    "date",
    "callsign",
    "registration"
]

flights = filtered_df[flight_columns].drop_duplicates()

#make a summary

flight_columns = ["date", "callsign", "registration"]

# Count surveillance points for each flight
flight_summary = (
    filtered_df
    .groupby(flight_columns)
    .size()
    .reset_index(name="point_count")
)

print("\n===== Scanned Data Summary =====")

print("Requested days:", scan_days)
print("Start date:", start_date.date())
print("End date:", last_date.date())
print("Calendar days covered:",
      (last_date - start_date).days + 1)
print("Actual days recorded:", len(scanned_dates))
print("Total scanned rows:", total_scanned_rows)

print("\n===== Route Filtering Summary =====")

print("Routes:", ", ".join(routes))
print("Tolerance (NM):", tolerance)
print("Minimum points required:", min_points)
'''
print("Flights before filtering:", before_flights)
print("Flights after filtering:", after_flights)
print("Removed flights:", before_flights - after_flights)
print("Points before filtering:", before_points)
print("Points after filtering:", after_points)
print("Removed points:", before_points - after_points)
'''
print("\n===== Points per Flight =====")

print("Mean:", round(flight_summary["point_count"].mean(), 2))
print("Median:", flight_summary["point_count"].median())
print("Minimum:", flight_summary["point_count"].min())
print("Maximum:", flight_summary["point_count"].max())
print("Standard deviation:",
      round(flight_summary["point_count"].std(), 2))

filtered_df.to_csv(
    "/Users/chenyangli/Desktop/AbovePacificOcean/data/segments_filtered.csv",
    index=False
)

flight_summary.to_csv(
    "/Users/chenyangli/Desktop/AbovePacificOcean/data/flight_summary.csv",
    index=False
)

#visual
#points distribution
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))

plt.hist(
    flight_summary["point_count"],
    bins=45,
    range=(5, 50),
    edgecolor="black"
)

plt.axvline(
    flight_summary["point_count"].mean(),
    color="red",
    linestyle="--",
    label="Mean"
)

plt.axvline(
    flight_summary["point_count"].median(),
    color="green",
    linestyle="--",
    label="Median"
)

plt.xlim(5, 50)
plt.xticks(range(5, 51, 5))

plt.xlabel("Number of points per flight")
plt.ylabel("Number of flights")
plt.title("Distribution of Surveillance Points Across Selected Routes (5–50)")
plt.legend()
plt.show()
