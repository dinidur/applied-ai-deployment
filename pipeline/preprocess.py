"""Pipeline step 1 - split the labelled Paddy Doctor images into train / validation / test.

Runs inside a SageMaker Processing job (SKLearn container).
Split logic REUSED from Noob Dev MP3 notebook cell 12 (70/15/15, stratified, seed 42).
NEW: optional per-class cap (--samples-per-class) to keep cloud cost low on test runs.

Input : /opt/ml/processing/input/train.csv  and  /opt/ml/processing/input/train_images/<label>/<id>.jpg
Output: /opt/ml/processing/{train,validation,test}/<label>/<id>.jpg  +  split_summary.json
"""

import argparse
import json
import os
import shutil

import pandas as pd
from sklearn.model_selection import train_test_split

BASE = "/opt/ml/processing"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-per-class", type=int, default=0,
                        help="0 = use every labelled image")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(os.path.join(BASE, "input", "train.csv"))
    if args.samples_per_class > 0:
        # Shuffle once, then keep the first N rows of each class (works on any pandas version).
        shuffled = df.sample(frac=1, random_state=args.seed)
        df = shuffled[shuffled.groupby("label").cumcount() < args.samples_per_class]

    train_df, temp_df = train_test_split(df, train_size=0.70, stratify=df["label"],
                                         random_state=args.seed, shuffle=True)
    valid_df, test_df = train_test_split(temp_df, train_size=0.50, stratify=temp_df["label"],
                                         random_state=args.seed, shuffle=True)

    summary = {}
    for name, part in (("train", train_df), ("validation", valid_df), ("test", test_df)):
        for row in part.itertuples():
            src = os.path.join(BASE, "input", "train_images", row.label, row.image_id)
            dst_dir = os.path.join(BASE, name, row.label)
            os.makedirs(dst_dir, exist_ok=True)
            shutil.copy(src, os.path.join(dst_dir, row.image_id))
        summary[name] = part["label"].value_counts().sort_index().to_dict()
        print(f"{name}: {len(part)} images")

    # Printed to the job log (CloudWatch) as evidence of the split. Not written into the
    # image folders, because every sub-folder there is read as a class.
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
