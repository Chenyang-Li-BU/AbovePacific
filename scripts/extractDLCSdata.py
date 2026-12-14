import pandas as pd
import numpy as np

file_path = r"/Users/chenyangli/Desktop/data/DLCS20242025.txt"

df = pd.read_csv(
    file_path,
    sep=r"\s+",
    header=None,
    usecols=[0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15]
)

df.columns = [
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

print(df.head())
print("Total rows:", len(df))