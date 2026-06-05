import pandas as pd
import argparse
from collections import defaultdict
import heapq
import os


def aggregate_campaigns(input_file):

    stats = defaultdict(
        lambda: {
            "impressions": 0,
            "clicks": 0,
            "spend": 0.0,
            "conversions": 0
        }
    )

    chunks = pd.read_csv(
        input_file,
        chunksize=100000,
        usecols=[
            "campaign_id",
            "impressions",
            "clicks",
            "spend",
            "conversions"
        ],
        dtype={
            "campaign_id": "category",
            "impressions": "uint32",
            "clicks": "uint32",
            "spend": "float64",
            "conversions": "uint32"
        }
    )

    for chunk in chunks:

        grouped = chunk.groupby(
            "campaign_id",
            observed=True
        ).agg({
            "impressions": "sum",
            "clicks": "sum",
            "spend": "sum",
            "conversions": "sum"
        })

        for campaign, row in grouped.iterrows():

            stats[campaign]["impressions"] += int(row["impressions"])
            stats[campaign]["clicks"] += int(row["clicks"])
            stats[campaign]["spend"] += float(row["spend"])
            stats[campaign]["conversions"] += int(row["conversions"])

    return stats


def build_result(stats):

    results = []

    for campaign, data in stats.items():

        total_impressions = data["impressions"]
        total_clicks = data["clicks"]
        total_spend = data["spend"]
        total_conversions = data["conversions"]

        ctr = (
            total_clicks / total_impressions
            if total_impressions > 0
            else 0.0
        )

        cpa = (
            total_spend / total_conversions
            if total_conversions > 0
            else None
        )

        results.append({
            "campaign_id": campaign,
            "total_impressions": total_impressions,
            "total_clicks": total_clicks,
            "total_spend": total_spend,
            "total_conversions": total_conversions,
            "CTR": ctr,
            "CPA": cpa
        })

    return results


def format_for_export(df):

    df = df.copy()

    df["total_spend"] = df["total_spend"].map(
        lambda x: f"{x:.2f}"
    )

    df["CTR"] = df["CTR"].map(
        lambda x: f"{x:.4f}"
    )

    df["CPA"] = df["CPA"].map(
        lambda x: f"{x:.2f}" if pd.notna(x) else ""
    )

    return df


def save_results(results, output_dir):

    os.makedirs(output_dir, exist_ok=True)

    top_ctr = heapq.nlargest(
        10,
        results,
        key=lambda x: x["CTR"]
    )

    top_cpa = heapq.nsmallest(
        10,
        [r for r in results if r["CPA"] is not None],
        key=lambda x: x["CPA"]
    )

    top_ctr_df = format_for_export(
        pd.DataFrame(top_ctr)
    )

    top_cpa_df = format_for_export(
        pd.DataFrame(top_cpa)
    )

    top_ctr_df.to_csv(
        os.path.join(output_dir, "top10_ctr.csv"),
        index=False
    )

    top_cpa_df.to_csv(
        os.path.join(output_dir, "top10_cpa.csv"),
        index=False
    )


def main():

    parser = argparse.ArgumentParser(
        description="Aggregate campaign metrics and generate Top-10 CTR / CPA reports."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Input CSV file path"
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Output directory"
    )

    args = parser.parse_args()

    stats = aggregate_campaigns(args.input)

    results = build_result(stats)

    save_results(results, args.output)

    print("Processing completed.")
    print(f"Output directory: {args.output}")


if __name__ == "__main__":
    main()