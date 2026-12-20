"""Extract and summarize REQUEST messages from the matched CPDLC CSV."""

import argparse
from calendar import month_abbr
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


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
    plot_weather_deviations(requests_path)


def plot_weather_deviations(requests_path):
    """Read the extracted requests and chart weather deviations by month."""
    monthly_counts = Counter()
    invalid_dates = 0
    with pd.read_csv(
        requests_path,
        usecols=lambda column: column in {"date", "message"},
        dtype=str,
        chunksize=CHUNK_SIZE,
    ) as chunks:
        for chunk in chunks:
            if "date" not in chunk.columns:
                print("Monthly chart skipped because the requests CSV has no date column.")
                return

            messages = chunk["message"].str.upper()
            matches = messages.str.contains(r"\bWEATHER\b", na=False) & (
                messages.str.contains(r"\bDEVIATION\b", na=False)
            )
            dates = pd.to_datetime(
                chunk.loc[matches, "date"], format="%Y-%m-%d", errors="coerce"
            )
            invalid_dates += int(dates.isna().sum())
            months = dates.dt.month.dropna().astype(int)
            monthly_counts.update(months.value_counts().to_dict())

    counts = [monthly_counts[month] for month in range(1, 13)]
    figure = Figure(figsize=(9, 4), layout="constrained")
    axis = figure.subplots()
    bars = axis.bar(month_abbr[1:], counts, color="#26757b")
    axis.bar_label(
        bars, labels=[str(count) if count else "" for count in counts], padding=3
    )
    axis.set_ylim(0, max(1, max(counts) * 1.18))
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis.set(
        title="Requests mentioning weather and deviation by month",
        xlabel="Month",
        ylabel="Number of requests",
    )
    chart_path = requests_path.with_name(
        f"{requests_path.stem}_weather_deviations_by_month.png"
    )
    figure.savefig(chart_path, dpi=150)

    print(f"Weather deviation requests plotted: {sum(counts):,}")
    if invalid_dates:
        print(f"Matching requests without a valid date: {invalid_dates:,}")
    print(f"Monthly chart: {chart_path}")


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
