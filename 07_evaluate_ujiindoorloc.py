
"""Evaluate the K-NN locator on the public UJIIndoorLoc dataset.

Explore:
    python 07_evaluate_ujiindoorloc.py --explore trainingData.csv

Evaluate one building and floor:
    python 07_evaluate_ujiindoorloc.py --train trainingData.csv --test validationData.csv --building 0 --floor 1

Use a holdout split from the training dataset:
    python 07_evaluate_ujiindoorloc.py --train trainingData.csv --building 0 --floor 1 --holdout 0.2

Self-test:
    python 07_evaluate_ujiindoorloc.py --selftest
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from locator import KNNLocator, error_stats
from ujiindoorloc import load_ujiindoorloc


def explore_dataset(csv_path):
    """Display scan counts and detected access points for each building and floor."""
    df = pd.read_csv(csv_path)
    wap_cols = [c for c in df.columns if c.startswith("WAP")]

    if not wap_cols:
        raise SystemExit("No WAP access point columns found in the CSV file.")

    print(f"\nDataset: {csv_path}")
    print(f"Total scans: {len(df)}")
    print(f"Total access point columns: {len(wap_cols)}\n")

    print("Scans and access points by building and floor:")

    grouped = df.groupby(["BUILDINGID", "FLOOR"])

    for (building, floor), group in grouped:
        detected = (
            group[wap_cols].notna() & group[wap_cols].ne(100)
        ).any(axis=0).sum()

        print(
            f"Building {building}, Floor {floor}: "
            f"{len(group)} scans | {detected} access points heard"
        )


def get_ap_count(csv_path, building, floor):
    """Count access points detected at least once in the selected building and floor."""
    df = pd.read_csv(csv_path)
    wap_cols = [c for c in df.columns if c.startswith("WAP")]

    selected = df[
        (df["BUILDINGID"] == building) &
        (df["FLOOR"] == floor)
    ]

    return int(
        (selected[wap_cols].notna() & selected[wap_cols].ne(100))
        .any(axis=0)
        .sum()
    )


def main():
    parser = argparse.ArgumentParser(
        description="Explore and evaluate the UJIIndoorLoc dataset."
    )

    parser.add_argument("--explore", metavar="CSV")
    parser.add_argument("--train")
    parser.add_argument("--test")
    parser.add_argument("--building", type=int)
    parser.add_argument("--floor", type=int)
    parser.add_argument("--holdout", type=float)
    parser.add_argument("--selftest", action="store_true")

    args = parser.parse_args()

    # Step 16: Explore the dataset without performing evaluation.
    if args.explore:
        explore_dataset(args.explore)
        return

    # Optional self-test using simulated data.
    if args.selftest:
        rm = pd.read_csv("data/radio_map.csv")
        te = pd.read_csv("data/test_set.csv")

        cols = [c for c in rm.columns if c.startswith("AP")]

        for name, data in (
            ("results/_fake_train.csv", rm),
            ("results/_fake_test.csv", te)
        ):
            fake = (
                data[cols]
                .replace(-105.0, 100)
                .rename(columns={c: f"WAP{c[2:]}" for c in cols})
            )
            fake["LONGITUDE"] = data.x_m
            fake["LATITUDE"] = data.y_m
            fake["FLOOR"] = 0
            fake["BUILDINGID"] = 0
            fake.to_csv(name, index=False)

        args.train = "results/_fake_train.csv"
        args.test = "results/_fake_test.csv"

        print(
            "SELF-TEST on FAKE simulated data in UJIIndoorLoc format. "
            "Do not report these numbers.\n"
        )

    if not args.train:
        raise SystemExit("Provide --train or use --selftest.")

    if (args.building is None) != (args.floor is None):
        raise SystemExit("Provide both --building and --floor.")

    if args.holdout is not None and not (0 < args.holdout < 1):
        raise SystemExit("--holdout must be greater than 0 and less than 1.")

    if args.holdout is None and not args.test:
        raise SystemExit("Provide --test or use --holdout.")

    # Load training data.
    Xtr, xytr, btr, ftr = load_ujiindoorloc(args.train)

    # Select one building and floor if requested.
    if args.building is not None:
        train_mask = (btr == args.building) & (ftr == args.floor)
        Xtr, xytr = Xtr[train_mask], xytr[train_mask]
        btr, ftr = btr[train_mask], ftr[train_mask]

        if len(Xtr) == 0:
            raise SystemExit("No training scans found for the selected building and floor.")

        ap_count = get_ap_count(args.train, args.building, args.floor)

    else:
        ap_count = None

    # Prepare the test data.
    if args.holdout is not None:
        # Split the selected training data into training and test portions.
        rng = np.random.default_rng(42)
        indices = rng.permutation(len(Xtr))

        test_count = max(1, int(round(len(indices) * args.holdout)))

        if test_count >= len(indices):
            raise SystemExit("Not enough training scans for the requested holdout.")

        test_indices = indices[:test_count]
        train_indices = indices[test_count:]

        Xte, xyte = Xtr[test_indices], xytr[test_indices]
        bte, fte = btr[test_indices], ftr[test_indices]

        Xtr, xytr = Xtr[train_indices], xytr[train_indices]
        btr, ftr = btr[train_indices], ftr[train_indices]

        method = f"Training-data holdout ({args.holdout:.0%})"

    else:
        Xte, xyte, bte, fte = load_ujiindoorloc(args.test)

        if args.building is not None:
            test_mask = (bte == args.building) & (fte == args.floor)
            Xte, xyte = Xte[test_mask], xyte[test_mask]
            bte, fte = bte[test_mask], fte[test_mask]

        method = "Official validation dataset"

    if len(Xte) == 0:
        raise SystemExit(
            "No test scans found for this building and floor. "
            "Try the --holdout option."
        )

    if len(Xtr) == 0:
        raise SystemExit("No training scans available after filtering.")

    print("\nUJIIndoorLoc evaluation")
    print(f"Training scans: {len(Xtr)}")
    print(f"Test scans: {len(Xte)}")
    print(f"Training access point columns: {Xtr.shape[1]}")
    print(f"Evaluation method: {method}")

    if args.building is not None:
        print(f"Selected building: {args.building}")
        print(f"Selected floor: {args.floor}")
        print(f"Access points heard on selected floor: {ap_count}")

    if len(Xte) < 30:
        print(
            "\nWARNING: Fewer than 30 test scans are available. "
            "Consider using --holdout 0.2 as instructed."
        )

    # Use zone classification when evaluating multiple buildings/floors.
    if args.building is None:
        train_zones = btr * 10 + ftr
        test_zones = bte * 10 + fte
    else:
        train_zones = None
        test_zones = None

    rows = []

    for k in (1, 3, 5):
        if train_zones is None:
            positions, _ = KNNLocator(k).fit(Xtr, xytr).predict(Xte)
        else:
            positions, predicted_zones = (
                KNNLocator(k).fit(Xtr, xytr, train_zones).predict(Xte)
            )

        errors = np.linalg.norm(positions - xyte, axis=1)

        row = {
            "k": k,
            **error_stats(errors),
            "building": args.building,
            "floor": args.floor,
            "access_points_heard": ap_count,
            "evaluation_method": method
        }

        if train_zones is not None:
            row["building_acc_pct"] = 100 * float(
                ((predicted_zones // 10) == bte).mean()
            )
            row["floor_acc_pct"] = 100 * float(
                (predicted_zones == test_zones).mean()
            )

        rows.append(row)

    results = pd.DataFrame(rows).round(2)

    print("\nEvaluation results:")
    print(results.to_string(index=False))

    # Save results.
    Path("results").mkdir(exist_ok=True)
    output_path = "results/ujiindoorloc_results.csv"
    results.to_csv(output_path, index=False)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()

