"""Delete billable resources once evidence is captured.

    python scripts/cleanup.py            # dry run - lists what would be deleted
    python scripts/cleanup.py --yes      # deletes endpoint, endpoint configs, models

Not touched (delete by hand if wanted): the S3 bucket, the Model Registry group
(keeps your evidence) and the SAM stack (`sam delete`).
"""

import argparse
import os

import boto3

ENDPOINT = os.environ.get("ENDPOINT_NAME", "paddy-cnn-endpoint")
sm = boto3.client("sagemaker")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--yes", action="store_true")
    args = p.parse_args()

    configs = [c["EndpointConfigName"] for c in
               sm.list_endpoint_configs(NameContains="paddy-cnn", MaxResults=100)["EndpointConfigs"]]
    models = [m["ModelName"] for m in sm.list_models(NameContains="paddy-cnn", MaxResults=100)["Models"]]
    print("endpoint:", ENDPOINT)
    print("endpoint configs:", configs)
    print("models:", models)
    if not args.yes:
        print("\nDry run. Re-run with --yes to delete.")
        return
    try:
        sm.delete_endpoint(EndpointName=ENDPOINT)
    except sm.exceptions.ClientError as exc:
        print("endpoint:", exc)
    for c in configs:
        sm.delete_endpoint_config(EndpointConfigName=c)
    for m in models:
        sm.delete_model(ModelName=m)
    print("Deleted. Remember: `sam delete` for the API stack.")


if __name__ == "__main__":
    main()
