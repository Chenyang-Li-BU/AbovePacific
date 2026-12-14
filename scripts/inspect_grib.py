"""List distinct GRIB2 fields, levels, units, grids and forecast steps."""
import argparse
from collections import defaultdict
from pathlib import Path

from eccodes import codes_get, codes_grib_multi_support_on, codes_grib_new_from_file, codes_release


def inspect(path):
    codes_grib_multi_support_on()
    fields = defaultdict(set)
    times = set()
    with path.open('rb') as stream:
        while (message := codes_grib_new_from_file(stream)) is not None:
            try:
                key = tuple(codes_get(message, k) for k in (
                    'shortName', 'name', 'units', 'typeOfLevel', 'gridType',
                    'numberOfPoints', 'stepRange'))
                fields[key].add(codes_get(message, 'level'))
                times.add((codes_get(message, 'dataDate'), codes_get(message, 'dataTime')))
            finally:
                codes_release(message)
    print(f'{path}\nInitialization (UTC): {sorted(times)}')
    for field, levels in sorted(fields.items()):
        print(f'{field}: {sorted(levels)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', type=Path)
    inspect(parser.parse_args().file)
