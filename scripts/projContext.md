# Research Project: Prediction of Pilot-Initiated Requests in Oceanic Airspace

## 1. Research Background and Objective

I am a graduate student conducting research on air traffic management (ATM) and aircraft surveillance in oceanic airspace over the Pacific Ocean, primarily involving flights between Japan and North America.

The ultimate objective of my research is to develop a machine learning model that predicts when pilots will initiate requests to air traffic control (ATC), particularly requests related to:

- Climbing to a higher flight level.
- Descending to a lower flight level.
- Maintaining the current flight level.
- Other altitude-related operational requests.

I want to investigate the relationship between aircraft trajectories, flight conditions, communication history, surrounding traffic, weather conditions, and pilot decision-making.

Eventually, I would like to predict the probability of a pilot making a particular request within a future time window, such as the next 5, 10 or 15 minutes.

## 2. Geographical Scope

My professor instructed me to initially focus on a specific section of the oceanic airway R220, consisting of the following three waypoints:

| Waypoint | Latitude | Longitude |
|---|---:|---:|
| NIPPI | 49.710000 | 159.346667 |
| NOGAL | 46.216667 | 153.003336 |
| NUBDA | 42.391050 | 147.475761 |

The selected route consists of two segments:

- NIPPI to NOGAL.
- NOGAL to NUBDA.

The total distance is approximately 660 nautical miles.

I have implemented a geographical filtering algorithm using cross-track distance and along-track distance based on spherical Earth geometry.

The current cross-track tolerance is an adjustable parameter, initially set to 10 nautical miles on either side of the route centerline.

## 3. DLCS Surveillance Dataset

The original surveillance data is stored in large TXT files with whitespace-separated columns.

Each row contains 20 columns with the following structure. The column indices below are zero-based Python indices.

| Index | Content |
|---:|---|
| 0 | Date |
| 1 | Time |
| 2 | Callsign (DLCS) |
| 3 | Aircraft registration number |
| 4 | Timestamp 1, expressed in seconds within an hour |
| 5 | Longitude 1 |
| 6 | Latitude 1 |
| 7 | Altitude 1, in feet |
| 8–11 | Unused fields containing zeros |
| 12 | Timestamp 2, earlier than Timestamp 1 |
| 13 | Longitude 2 |
| 14 | Latitude 2 |
| 15 | Altitude 2, in feet |
| 16–19 | Unused fields containing zeros |

There are two groups of position and timestamp information in each row.

Our current hypothesis is that the first group may represent an updated or extrapolated aircraft position in the ground surveillance system, while the second group may represent an earlier position reported by the aircraft. However, this interpretation has not yet been confirmed by the official dataset documentation.

The original date format is `YY-MM-DD`, for example, `22-01-01`.

After extraction, the dates are converted to `YYYY-MM-DD`.

The processed surveillance DataFrame has the following columns:

```python
[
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
```

## 4. DLCS Data Processing Completed So Far

I have implemented a Python script using Pandas and NumPy that:

1. Reads the original TXT file in chunks to reduce memory consumption.
2. Extracts only the necessary columns.
3. Allows the user to specify the number of days to scan from the first recorded date.
4. Allows full-file scanning by setting `scan_days = None`.
5. Filters surveillance points geographically using the selected R220 route segments.
6. Combines geographically filtered chunks.
7. Groups surveillance points by date, callsign and aircraft registration.
8. Removes flights with fewer than five surveillance points within the selected route corridor.
9. Calculates statistical summaries.
10. Exports the filtered surveillance data and flight summaries to CSV files.

The main adjustable parameters are:

```python
scan_days = None
chunk_size = 100000
tolerance = 10
min_points = 5
```

The current flight identification method is:

```python
flight_columns = [
    "date",
    "callsign",
    "registration"
]
```

This is a preliminary identification method and may split flights crossing midnight.

The main output files are:

- `segments_filtered.csv`: All retained surveillance points across the selected R220, M523, R580, and A590 segments.
- `flight_summary.csv`: Each selected flight and its number of retained surveillance points across those segments.

The statistical outputs include:

- Starting and ending dates of the scanned data.
- Number of calendar days and recorded dates.
- Total scanned surveillance records.
- Number of selected flights.
- Number of removed flights.
- Mean, median, minimum, maximum and standard deviation of surveillance points per flight.

I have also plotted a histogram showing the distribution of surveillance points per flight. Some flights have unusually large numbers of points, reaching several hundred records.

## 5. CPDLC Communication Dataset

I also have a separate dataset containing Controller–Pilot Data Link Communications (CPDLC).

The original data is stored in CSV files. The relevant columns are:

| Original column number | Python index | Content |
|---:|---:|---|
| 1 | 0 | Date |
| 3 | 2 | Later timestamp |
| 8 | 7 | Callsign |
| 9 | 8 | Aircraft registration number |
| 12 | 11 | R/S communication direction |
| 15 | 14 | Earlier timestamp |
| 16 | 15 | Time difference for R records |
| 21 | 20 | Message content |

The extracted DataFrame uses the following column names:

```python
[
    "date",
    "time_later",
    "callsign",
    "registration",
    "RS",
    "time_earlier",
    "time_difference",
    "message"
]
```

The date format is `YYYY-MM-DD`.

The communication messages are generally written in uppercase English, for example:

```text
REQUEST CLIMB TO FL350
REQUEST DESCENT TO FL310
CLIMB TO FL350
MAINTAIN FL350
WILCO
UNABLE
```

Pilot requests must be distinguished from ATC instructions and responses.

The exact meaning of the R/S flag and the two timestamps still needs to be verified against the dataset documentation.

## 6. Matching DLCS and CPDLC Data

I am developing a separate Python script to associate CPDLC messages with the selected R220 flights.

The current matching conditions are:

- Same date.
- Same callsign.
- Same aircraft registration number.

There are formatting differences between the datasets:

- Some callsigns contain leading or trailing whitespace.
- Some CPDLC registration numbers contain one or more leading dots.
- Capitalization may differ.

Therefore, identifiers are normalized before matching using:

```python
def clean_identifiers(df):

    df["callsign"] = (
        df["callsign"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    df["registration"] = (
        df["registration"]
        .astype("string")
        .str.strip()
        .str.lstrip(".")
        .str.strip()
        .str.upper()
    )

    return df
```

After flight-level matching, I intend to:

1. Determine the first and last observed timestamps within R220 for each flight.
2. Retain CPDLC messages occurring within that interval.
3. Associate each message with the most recent preceding surveillance point using `pd.merge_asof()`.
4. Calculate the time difference between the communication event and the matched surveillance observation.

The initial maximum matching gap is 10 minutes, but this is adjustable and requires further investigation.

For predictive modeling, future surveillance observations must not be used as input features.

## 7. Current Research Stage: Altitude Change and Reporting Frequency

I have completed the initial geographical extraction of the DLCS surveillance data.

My professor suggested that flights with unusually large numbers of surveillance records may have experienced more operational events, such as:

- Deviating from the planned route.
- Changing altitude.
- Making multiple altitude-related requests.
- Triggering additional surveillance reports.

This is currently a research hypothesis, not a confirmed relationship.

My next objective is to investigate the relationship between surveillance reporting frequency and actual aircraft altitude changes.

I want to develop a new Python script that reads `segments_filtered.csv` rather than processing the original TXT files again.

The initial analysis should include:

- Sorting surveillance observations chronologically for each flight.
- Calculating altitude differences between consecutive observations.
- Detecting altitude changes exceeding 500 feet.
- Distinguishing climbs from descents.
- Counting flights experiencing significant altitude changes.
- Calculating the number of altitude-change events per flight.
- Investigating the distribution of altitude changes.
- Comparing surveillance point counts between flights with and without altitude changes.
- Investigating whether flights with more altitude-change events tend to produce more surveillance records.

The initial altitude-change threshold should be adjustable:

```python
altitude_threshold = 500  # feet
```

An important methodological issue is that a single continuous climb may generate multiple consecutive surveillance points with altitude differences exceeding 500 feet. These observations should not automatically be counted as separate climb events.

Similarly, a gradual climb may consist of consecutive altitude differences smaller than 500 feet even though the total altitude change is greater than 500 feet.

Therefore, I eventually want to distinguish individual altitude-change observations from complete climb or descent events.

Actual altitude changes must also be distinguished from pilot requests, because not every request is approved, and not every altitude change necessarily originates from a pilot request.

## 8. Future Research Directions

After the preliminary statistical analysis, I intend to integrate additional information:

### Aircraft state

- Current altitude.
- Longitude and latitude.
- Ground speed.
- Vertical speed.
- Heading.
- Aircraft type.

### Historical trajectory

- Time spent at the current flight level.
- Previous altitude changes.
- Previous climb and descent events.
- Distance travelled along the route.
- Elapsed flight time, if available.

### Communication history

- Previous pilot requests.
- Requested flight levels.
- Time since the previous request.
- ATC approvals and rejections.

### Surrounding traffic

- Nearby aircraft.
- Relative horizontal and vertical distances.
- Occupancy of higher and lower flight levels.
- Traffic density.

### Meteorological conditions

- Wind speed and direction.
- Temperature.
- Turbulence-related information.
- Historical three-dimensional numerical weather data.

## 9. Machine Learning Objectives

The initial prediction task will likely be binary classification:

Given the current aircraft state and historical information, predict whether a pilot will initiate an altitude-related request within the next specified time window.

Potential models include:

- Logistic regression.
- XGBoost.
- LSTM.
- Transformer.
- Survival analysis for time-to-event prediction.

Potential evaluation metrics include:

- Precision.
- Recall.
- F1 score.
- AUPRC.
- False alarms per flight hour.
- Advance warning time.

Training and testing datasets should be separated by complete flights and preferably by date to prevent data leakage.

## 10. Programming Requirements and Preferences

When helping me develop scripts for this project:

- Use Python, primarily Pandas, NumPy and Matplotlib.
- Keep the code simple, readable and modular.
- Clearly explain filtering and matching conditions.
- Use adjustable variables for thresholds and date ranges.
- Consider memory efficiency because the original datasets are very large.
- Use chunk-based processing when appropriate.
- Do not modify or overwrite original data files.
- Export processed results to separate CSV files.
- Include useful statistical summaries and visualizations.
- Preserve the established column names unless there is a reason to change them.
- Clearly distinguish confirmed data definitions from assumptions.
- Avoid data leakage when constructing predictive features.

The original aviation datasets are confidential. All processing should be performed locally, and scripts should not require uploading raw surveillance or communication data to external services.
