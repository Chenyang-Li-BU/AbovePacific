import pandas as pd
from pathlib import Path

cpdlc_folder = Path(r"/Users/chenyangli/Desktop/data/CPDLC")


surveillance_path = r"/Users/chenyangli/Desktop/AbovePacificOcean/data/segments_filtered.csv"

usecols = [0, 2, 7, 8, 11, 14, 15, 20]

column_names = [
    "date",
    "time_later",
    "callsign",
    "registration",
    "RS",
    "time_earlier",
    "time_difference",
    "message"
]
# =============================
# Adjustable parameters
# =============================

start_date = pd.Timestamp("2024-01-01")
scan_days = 30

end_date = start_date + pd.Timedelta(days=scan_days - 1)
chunk_size = 100000

if scan_days < 1:
    raise ValueError("scan_days must be at least 1.")

# Generate the CPDLC file list for the selected date range
cpdlc_files = []
missing_files = []

for date in pd.date_range(start_date, end_date):
    cpdlc_path = cpdlc_folder / f"CF00ODLST_DL-CPDLC_{date:%Y%m%d}.csv"

    if cpdlc_path.is_file():
        cpdlc_files.append(cpdlc_path)
    else:
        missing_files.append(cpdlc_path)
        print(f"Missing file: {cpdlc_path.name}")

print("Requested date range:", start_date.date(), "to", end_date.date())
print("CPDLC files found:", len(cpdlc_files))
print("Missing CPDLC files:", len(missing_files))

if not cpdlc_files:
    raise FileNotFoundError("No CPDLC files found in the selected date range.")

# Read DLCS data
surveillance = pd.read_csv(surveillance_path)

# Convert date format
surveillance["date"] = pd.to_datetime(
    surveillance["date"],
    format="%Y-%m-%d"
).dt.normalize()

print("Rows before filtering:", len(surveillance))

# Filter by date
surveillance = surveillance[
    surveillance["date"].between(start_date, end_date)
].copy()
#functions for remove white space or other formatting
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

#clean formatting
surveillance = clean_identifiers(surveillance)

print("Rows after filtering:", len(surveillance))
print("Start date:", surveillance["date"].min())
print("End date:", surveillance["date"].max())
print("Unique days:", surveillance["date"].nunique())



# Generate flight list after date filtering
flight_columns = ["date", "callsign", "registration"]

flight_list = (
    surveillance[flight_columns]
    .drop_duplicates()
)

print("Selected flights:", len(flight_list))
print(flight_list.head())

#read and extract info from CPDLC
matched_chunks = []

total_scanned = 0
total_matched = 0

for cpdlc_path in cpdlc_files:
    print(f"\nProcessing file: {cpdlc_path.name}")

    for i, chunk in enumerate(pd.read_csv(
        cpdlc_path,
        header=None,
        usecols=usecols,
        chunksize=chunk_size,
        dtype=str
    )):

        chunk.columns = column_names
        #clean leading dots
        chunk["registration"] = chunk["registration"].str.lstrip(".")
        #clean formatting
        chunk = clean_identifiers(chunk)

        print(chunk.head(10).to_string(index=False))
        total_scanned += len(chunk)

        # Convert date format
        chunk["date"] = pd.to_datetime(
            chunk["date"],
            format="%Y-%m-%d"
        ).dt.normalize()

        # Restrict to the surveillance date range
        chunk = chunk[
            chunk["date"].between(start_date, end_date)
        ]

        # Match flights selected by the route filter
        matched = chunk.merge(
            flight_list,
            on=flight_columns,
            how="inner"
        )

        total_matched += len(matched)

        if not matched.empty:
            matched_chunks.append(matched)

        print(
            f"Chunk {i + 1} | "
            f"Scanned: {total_scanned:,} | "
            f"Matched: {total_matched:,}",
            end="\r",
            flush=True
        )

    print()

print("\nScanning completed.")


if matched_chunks:
    cpdlc = pd.concat(
        matched_chunks,
        ignore_index=True
    )
else:
    cpdlc = pd.DataFrame(columns=column_names)

print("Total CPDLC rows scanned:", total_scanned)
print("Matched CPDLC messages:", len(cpdlc))

cpdlc.to_csv(
    "/Users/chenyangli/Desktop/AbovePacificOcean/data/R220_CPDLC_matched.csv",
    index=False
)
