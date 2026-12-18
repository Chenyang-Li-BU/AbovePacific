"""Extract and summarize REQUEST messages from the matched CPDLC CSV."""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


CHUNK_SIZE = 100_000
DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "data" / "R220_CPDLC_matched.csv"


def extract_requests(input_path, output_dir):
    requests_path = output_dir / f"{input_path.stem}_requests.csv"
    stats_path = output_dir / f"{input_path.stem}_request_stats.csv"
    message_counts = Counter()
    total_messages = 0
    weather_requests = 0
    output_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=output_dir) as temp_dir:
        temp_requests = Path(temp_dir) / requests_path.name
        temp_stats = Path(temp_dir) / stats_path.name
        with pd.read_csv(
            input_path, dtype=str, keep_default_na=False, chunksize=CHUNK_SIZE
        ) as chunks, temp_requests.open("w", encoding="utf-8", newline="") as output:
            for index, chunk in enumerate(chunks):
                if "message" not in chunk.columns:
                    raise ValueError("The input CSV must contain a 'message' column.")

                total_messages += len(chunk)
                normalized = (
                    chunk["message"].str.upper().str.split().str.join(" ")
                )
                matches = normalized.str.match(r"^REQUEST\b", na=False)
                request_messages = normalized[matches]
                contains_weather = request_messages.str.contains(r"\bWEATHER\b", na=False)
                weather_requests += int(contains_weather.sum())
                requests = chunk.loc[matches].assign(contains_weather=contains_weather)
                requests.to_csv(output, index=False, header=index == 0)
                message_counts.update(request_messages.value_counts().to_dict())

        stats = pd.DataFrame(
            message_counts.items(), columns=["normalized_message", "count"]
        ).sort_values(["count", "normalized_message"], ascending=[False, True])
        total_requests = sum(message_counts.values())
        stats["request_keyword"] = (
            stats["normalized_message"].str.extract(r"^REQUEST\b\W*(\w+)", expand=False)
        )
        stats["percent_of_requests"] = 100 * stats["count"] / total_requests
        stats.to_csv(temp_stats, index=False, float_format="%.2f")
        temp_requests.replace(requests_path)
        temp_stats.replace(stats_path)

    percentage = 100 * total_requests / total_messages if total_messages else 0
    weather_percentage = 100 * weather_requests / total_requests if total_requests else 0
    print(f"CPDLC messages scanned: {total_messages:,}")
    print(f"REQUEST messages: {total_requests:,} ({percentage:.2f}%)")
    print(
        f"Requests mentioning WEATHER: {weather_requests:,} "
        f"({weather_percentage:.2f}% of requests)"
    )
    for keyword, count in (
        stats.groupby("request_keyword", dropna=False)["count"].sum()
        .sort_values(ascending=False)
        .items()
    ):
        label = keyword if pd.notna(keyword) else "(no following word)"
        print(f"  {label}: {count:,}")
    print(f"Extracted rows: {requests_path}")
    print(f"Message statistics: {stats_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input_csv", nargs="?", type=Path, default=DEFAULT_INPUT,
        help="Matched CPDLC CSV (default: data/R220_CPDLC_matched.csv).",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Output directory (default: input directory)."
    )
    args = parser.parse_args()
    try:
        extract_requests(args.input_csv, args.output_dir or args.input_csv.parent)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
