
import requests
from bs4 import BeautifulSoup
from pathlib import Path
from urllib.parse import urljoin
import time

# ================= SETTINGS =================

BASE_URL = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/"

YEAR = 2024
MONTH = 1

START_DAY = 1
END_DAY = 3

SAVE_DIR = Path(__file__).resolve().parents[1] / "data"

KEYWORD = "_GSM_"  # Global Spectral Model only

DRY_RUN = False  # Set to True to list files without downloading

# ============================================

session = requests.Session()
total = 0

for day in range(START_DAY, END_DAY + 1):

    url = f"{BASE_URL}{YEAR}/{MONTH:02d}/{day:02d}/"

    print(f"\nScanning: {url}")

    response = session.get(url, timeout=60)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    day_dir = SAVE_DIR / str(YEAR) / f"{MONTH:02d}" / f"{day:02d}"

    for link in soup.find_all("a", href=True):

        filename = link["href"]

        if not filename.endswith(".bin"):
            continue

        if KEYWORD not in filename:
            continue

        total += 1
        file_url = urljoin(url, filename)
        save_path = day_dir / filename

        if save_path.exists():
            print(f"Skipping: {filename}")
            continue

        if DRY_RUN:
            print(f"Found: {filename}")
            continue

        day_dir.mkdir(parents=True, exist_ok=True)

        print(f"Downloading: {filename}")

        temp_path = save_path.with_suffix(".bin.part")

        with session.get(file_url, stream=True, timeout=120) as r:
            r.raise_for_status()

            with open(temp_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)

        temp_path.replace(save_path)

        print(f"Completed: {filename}")

        time.sleep(2)

    time.sleep(2)

print(f"\nTotal matching files: {total}")
