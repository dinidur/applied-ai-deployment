"""Human approval step in the Model Registry.

    python scripts/approve_model.py --list
    python scripts/approve_model.py --version 2 --approve --note "Checked eval report, macro F1 0.82"
    python scripts/approve_model.py --version 3 --reject  --note "Regression on brown_spot"

The same action is available in SageMaker Studio > Models > Model registry.
Approval is deliberately NOT automated: the pipeline proves the model is good enough
to consider; a person decides it is good enough to release.
"""

import argparse
import json
import os

import boto3

GROUP = os.environ.get("MODEL_PACKAGE_GROUP", "paddy-cnn")
sm = boto3.client("sagemaker")
s3 = boto3.client("s3")


def metrics_of(arn: str) -> dict:
    pkg = sm.describe_model_package(ModelPackageName=arn)
    uri = pkg.get("ModelMetrics", {}).get("ModelQuality", {}).get("Statistics", {}).get("S3Uri")
    if not uri:
        return {}
    bucket, key = uri.replace("s3://", "").split("/", 1)
    data = json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
    return {k: data.get(k) for k in ("macro_f1", "accuracy", "min_class_recall")}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--list", action="store_true")
    p.add_argument("--version", type=int)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--approve", action="store_true")
    g.add_argument("--reject", action="store_true")
    p.add_argument("--note", default="")
    args = p.parse_args()

    pkgs = sm.list_model_packages(ModelPackageGroupName=GROUP, SortBy="CreationTime",
                                  SortOrder="Descending")["ModelPackageSummaryList"]
    if args.list or not args.version:
        for pkg in pkgs:
            print(f"v{pkg['ModelPackageVersion']:<3} {pkg['ModelApprovalStatus']:<22} "
                  f"{metrics_of(pkg['ModelPackageArn'])}")
        return

    arn = next(p["ModelPackageArn"] for p in pkgs if p["ModelPackageVersion"] == args.version)
    status = "Approved" if args.approve else "Rejected"
    sm.update_model_package(ModelPackageArn=arn, ModelApprovalStatus=status,
                            ApprovalDescription=args.note or status)
    print(f"v{args.version} -> {status}")


if __name__ == "__main__":
    main()
