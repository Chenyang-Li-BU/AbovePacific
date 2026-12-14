"""Extract R220 pressure-level weather from local JMA GSM GRIB2 files."""
import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import numpy as np
import pandas as pd
import xarray as xr
from eccodes import (codes_get, codes_get_array, codes_get_values,
                     codes_grib_multi_support_on, codes_grib_new_from_file, codes_release)
from tqdm import tqdm

INPUT_DIR = Path(__file__).resolve().parents[1] / 'data' / '2024'
OUTPUT_DIR = INPUT_DIR.parent / 'filtered 2024'
START_DATE = '2024-01-01'
END_DATE = '2024-01-03'
LAT_MIN, LAT_MAX = 35.0, 52.0
LON_MIN, LON_MAX = 140.0, 162.0
PRESSURE_LEVELS = [150, 200, 250, 300, 400]
FILE_KEYWORD = 'GSM_GPV_Rgl_FD0000_grib2.bin'

# Coordinates from filterR220traj.py, in (latitude, longitude) order.
R220_WAYPOINTS = (
    ('NIPPI', 49 + 42/60 + 36/3600, 159 + 20/60 + 48/3600),
    ('NOGAL', 46 + 13/60, 153 + 12.01/3600),
    ('NUBDA', 42 + 23/60 + 27.78/3600, 147 + 28/60 + 32.74/3600),
)


FIELDS = {
    'u': ('u_wind_ms', 'm s**-1'),
    'v': ('v_wind_ms', 'm s**-1'),
    't': ('temperature_k', 'K'),
    'gh': ('geopotential_height_gpm', 'gpm'),
    'w': ('omega_pa_s', 'Pa s**-1'),
}
DIMS = ('time', 'pressure', 'latitude', 'longitude')
CSV_COLUMNS = ('datetime_utc latitude longitude pressure_hpa u_wind_ms v_wind_ms '
               'wind_speed_ms wind_direction_deg temperature_k temperature_c '
               'geopotential_height_gpm omega_pa_s').split()


def discover(root, expected):
    files = defaultdict(list)
    for path in sorted(root.rglob('*' + FILE_KEYWORD)):
        try:
            stamp = pd.Timestamp(datetime.strptime(path.name.split('_')[4], '%Y%m%d%H%M%S'))
        except (ValueError, IndexError):
            print(f'Invalid timestamp in filename: {path}')
            continue
        if stamp in expected:
            files[stamp].append(path)
    for stamp, candidates in files.items():
        if len(candidates) > 1:
            print(f'Duplicate {stamp} UTC: {candidates}')
    return files


def decode(path, stamp, reference_grid):
    fields, attrs = {}, {}
    grid = reference_grid
    layouts = {}
    with path.open('rb') as stream:
        while (msg := codes_grib_new_from_file(stream)) is not None:
            try:
                init = pd.Timestamp(f'{codes_get(msg, "dataDate"):08d}'
                                    f'T{codes_get(msg, "dataTime"):04d}')
                if init != stamp:
                    raise ValueError(f'GRIB initialization {init} differs from filename {stamp}')
                if codes_get(msg, 'typeOfLevel') != 'isobaricInhPa':
                    continue
                short = codes_get(msg, 'shortName')
                level = codes_get(msg, 'level')
                if short not in FIELDS or level not in PRESSURE_LEVELS:
                    continue
                name, units = FIELDS[short]
                if codes_get(msg, 'units') != units or codes_get(msg, 'stepRange') != '0':
                    raise ValueError(f'Unexpected units or forecast step for {short} at {level}')
                if (name, level) in fields:
                    raise ValueError(f'Duplicate GRIB field {short} at {level} hPa')
                grid_id = codes_get(msg, 'md5Section3')
                if grid_id not in layouts:
                    lat = codes_get_array(msg, 'latitudes')
                    lon = codes_get_array(msg, 'longitudes') % 360
                    mask = ((lat >= LAT_MIN) & (lat <= LAT_MAX) &
                            (lon >= LON_MIN) & (lon <= LON_MAX))
                    y, yi = np.unique(lat[mask], return_inverse=True)
                    x, xi = np.unique(lon[mask], return_inverse=True)
                    if not y.size or not x.size or np.unique(yi*x.size+xi).size != mask.sum() or mask.sum() != y.size*x.size:
                        raise ValueError('Bounded grid is empty or not rectangular')
                    if grid is None:
                        grid = (y, x)
                    if not all(np.array_equal(a, b) for a, b in zip(grid, (y, x))):
                        raise ValueError('Incompatible native grid within the bounding box')
                    layouts[grid_id] = mask, yi, xi
                mask, yi, xi = layouts[grid_id]
                vals = codes_get_values(msg)[mask]
                if codes_get(msg, 'bitmapPresent'):
                    vals[vals == codes_get(msg, 'missingValue')] = np.nan
                field = np.full(tuple(len(c) for c in grid), np.nan)
                field[yi, xi] = vals
                fields[name, level] = field
                attrs[name] = {'units': units, 'GRIB_shortName': short,
                               'GRIB_typeOfLevel': 'isobaricInhPa',
                               'long_name': codes_get(msg, 'name'),
                               'GRIB_paramId': codes_get(msg, 'paramId')}
            finally:
                codes_release(msg)
    if not fields:
        raise ValueError('No requested pressure-level fields')
    missing = [(name, level) for name, _ in FIELDS.values() for level in PRESSURE_LEVELS
               if (name, level) not in fields]
    if missing:
        print(f'{path.name} missing variable/level pairs: {missing}')
    blank = np.full(tuple(len(c) for c in grid), np.nan)
    layers = {name: (DIMS[1:], np.stack([fields.get((name, p), blank)
                                       for p in sorted(PRESSURE_LEVELS)]),
                     attrs.get(name, {'units': units}))
              for name, units in FIELDS.values()}
    return xr.Dataset(layers, coords={'pressure': sorted(PRESSURE_LEVELS),
                      'latitude': grid[0], 'longitude': grid[1]}).expand_dims(time=[stamp]), grid


def export(ds, output, files):
    ds['wind_speed_ms'] = np.hypot(ds.u_wind_ms, ds.v_wind_ms)
    ds['wind_direction_deg'] = ((270 - np.degrees(np.arctan2(ds.v_wind_ms, ds.u_wind_ms))) % 360).where(ds.wind_speed_ms > 0)
    ds['temperature_c'] = ds.temperature_k - 273.15
    for name, units in {'wind_speed_ms': 'm s**-1', 'wind_direction_deg': 'degrees',
                        'temperature_c': 'degree_Celsius', 'pressure': 'hPa',
                        'latitude': 'degrees_north', 'longitude': 'degrees_east'}.items():
        ds[name].attrs['units'] = units
    ds['wind_direction_deg'].attrs['long_name'] = 'Meteorological wind direction from true north'
    ds.time.attrs['timezone'] = 'UTC'
    ds.attrs.update(source='JMA GSM global GRIB2 analyses archived by Kyoto University RISH',
                    source_files='\n'.join(p.name for p in files), forecast_hour=0)
    stem = f'R220_weather_{START_DATE.replace("-", "")}_{END_DATE.replace("-", "")}'
    nc, csv = (output / f'{stem}.{ext}' for ext in ('nc', 'csv'))
    ds.to_netcdf(nc, engine='netcdf4')
    table = ds.to_dataframe(dim_order=DIMS).reset_index().rename(
        columns={'time': 'datetime_utc', 'pressure': 'pressure_hpa'})
    table.datetime_utc = table.datetime_utc.dt.strftime('%Y-%m-%dT%H:%M:%SZ')
    table[CSV_COLUMNS].to_csv(csv, index=False, na_rep='NaN')
    print(f'Dimensions: {dict(ds.sizes)}; CSV rows: {len(table):,}')
    for coord in ('latitude', 'longitude'):
        points = ds[coord].values
        print(f'{coord}: {points.min()} to {points.max()}; step {np.unique(np.diff(points))}')
    print('Available pressures:', ds.pressure.where(
        ds.to_array().notnull().any(dim=('variable', 'time', 'latitude', 'longitude')),
        drop=True).values)
    for name in ds.data_vars:
        print(f'{name} [{ds[name].attrs["units"]}]: {int(ds[name].isnull().sum())} missing')
    for path in (csv, nc):
        print(f'{path} ({path.stat().st_size:,} bytes)')


def plot(ds, output):
    stamp = pd.Timestamp('2024-01-01T00:00:00')
    if stamp not in ds.time:
        print('Reference time unavailable; skipping figures')
        return
    at_time = ds.sel(time=stamp)
    caption = '2024-01-01 00:00 UTC'
    if 250 in at_time.pressure:
        level = at_time.sel(pressure=250)
        for name, field, units in [('wind_vectors', None, 'm/s'),
                                   ('wind_speed', level.wind_speed_ms, 'm/s'),
                                   ('temperature', level.temperature_c, '°C')]:
            fig, ax = plt.subplots(constrained_layout=True)
            if field is None:
                stride = dict(latitude=slice(None, None, 3), longitude=slice(None, None, 3))
                wind = level.isel(**stride)
                arrows = ax.quiver(wind.longitude, wind.latitude, wind.u_wind_ms, wind.v_wind_ms, zorder=2)
                ax.quiverkey(arrows, .82, 1.08, 30, '30 m/s')
            else:
                colored = ax.pcolormesh(level.longitude, level.latitude, field, shading='auto')
                fig.colorbar(colored, ax=ax, label=units)
            _, lats, lons = zip(*R220_WAYPOINTS)
            outline = [path_effects.withStroke(linewidth=2.5, foreground='#243447')]
            ax.plot(lons, lats, color='#f4f7fa', linewidth=1, marker='o', markersize=3,
                    markeredgecolor='#243447', alpha=.85, zorder=1.5, path_effects=outline)
            for label, lat, lon in R220_WAYPOINTS:
                ax.annotate(label, (lon, lat), xytext=(-4, 5), textcoords='offset points',
                            ha='right', va='bottom', color='#f4f7fa', fontsize=7,
                            annotation_clip=True, path_effects=outline)

            ax.set(xlabel='Longitude (°E)', ylabel='Latitude (°N)',
                   title=f'{name.replace("_", " ").title()} at 250 hPa | {caption}')
            fig.savefig(output / f'{name}_250hpa.png', dpi=150)
            plt.close(fig)
    if 42 in at_time.latitude and 147 in at_time.longitude:
        profile = at_time.sel(latitude=42, longitude=147)
        for name, field, units in [('wind_speed', profile.wind_speed_ms, 'm/s'),
                                   ('temperature', profile.temperature_c, '°C')]:
            fig, ax = plt.subplots(constrained_layout=True)
            ax.plot(field, profile.pressure, '-o')
            ax.invert_yaxis()
            ax.grid(alpha=.3)
            ax.set(xlabel=f'{name.replace("_", " ").title()} ({units})', ylabel='Pressure (hPa)',
                   title=f'42°N, 147°E | {caption}')
            fig.savefig(output / f'{name}_profile.png', dpi=150)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=INPUT_DIR)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--first-only', action='store_true', help='Decode one file without exporting')
    args = parser.parse_args()
    expected = pd.date_range(START_DATE, pd.Timestamp(END_DATE)+pd.Timedelta(hours=18), freq='6h')
    candidates = discover(args.input_dir, expected)
    print(f'Matching files: {sum(map(len, candidates.values()))}')
    codes_grib_multi_support_on()
    records, used = [], []
    failed = 0
    grid = None
    for stamp in tqdm(sorted(candidates), desc='Decoding GSM', unit='timestamp'):
        for path in candidates[stamp]:
            try:
                ds, grid = decode(path, stamp, grid)
            except Exception as error:
                failed += 1
                print(f'Failed {path}: {error}')
                continue
            if args.first_only:
                print(ds)
                print({name: ds[name].attrs for name in ds.data_vars})
                return
            records.append(ds)
            used.append(path)
            break
    print(f'Processed: {len(used)}; failed: {failed}')
    if not records:
        raise SystemExit('No files decoded successfully')
    ds = xr.concat(records, dim='time', join='exact')
    print(f'Available UTC: {ds.time.to_index().tolist()}')
    print(f'Missing UTC: {expected.difference(ds.time.to_index()).tolist()}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    export(ds, args.output_dir, used)
    plot(ds, args.output_dir)


if __name__ == '__main__':
    main()
