# R220 GSM weather extraction

The extractor reads local JMA GSM global zero-hour GRIB2 analyses and saves the
CSV, NetCDF and five figures under `data/filtered 2024`. Original files are read
only. Edit the settings at the beginning of `scripts/extract_weather.py` to
change dates, bounds or pressure levels.

From the AbovePacific project folder in PowerShell:

```powershell
python -m pip install -r requirements.txt
python scripts/inspect_grib.py data/2024/01/01/Z__C_RJTD_20240101000000_GSM_GPV_Rgl_FD0000_grib2.bin
python scripts/extract_weather.py --first-only
python scripts/extract_weather.py
```

Use `--input-dir` and `--output-dir` to override the default folders. The two
vertical profiles show wind speed and temperature by pressure at 42°N, 147°E
at 00:00 UTC on January 1. The `omega_pa_s` field comes from GRIB short name
`w` with units of Pa/s. It represents vertical pressure velocity.
