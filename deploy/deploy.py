"""Release workflow for the paddy CNN - separate from the training pipeline.

    python deploy/deploy.py deploy                      # latest APPROVED version -> endpoint
    python deploy/deploy.py deploy --version 3          # a specific approved version
    python deploy/deploy.py rollback                    # previous approved version
    python deploy/deploy.py verify                      # what is live + smoke test

Rules this script enforces:
  * only model versions with ModelApprovalStatus == Approved can be deployed,
  * every endpoint config is tagged with the model package ARN, so "what is live?"
    always has an exact answer (used by verify and rollback),
  * a deployment is only reported as done after a smoke-test inference succeeds.
"""

import argparse
import json
import os
import sys
import time

import boto3

GROUP = os.environ.get("MODEL_PACKAGE_GROUP", "paddy-cnn")
ENDPOINT = os.environ.get("ENDPOINT_NAME", "paddy-cnn-endpoint")
NUM_CLASSES = 10

sm = boto3.client("sagemaker")
runtime = boto3.client("sagemaker-runtime")


def version_of(arn: str) -> int:
    return int(arn.rsplit("/", 1)[-1])


def approved_versions() -> list[dict]:
    pkgs, token = [], None
    while True:
        kw = {"ModelPackageGroupName": GROUP, "ModelApprovalStatus": "Approved",
              "SortBy": "CreationTime", "SortOrder": "Descending"}
        if token:
            kw["NextToken"] = token
        resp = sm.list_model_packages(**kw)
        pkgs += resp["ModelPackageSummaryList"]
        token = resp.get("NextToken")
        if not token:
            break
    return sorted(pkgs, key=lambda p: p["ModelPackageVersion"], reverse=True)


def live_package_arn() -> str | None:
    try:
        ep = sm.describe_endpoint(EndpointName=ENDPOINT)
    except sm.exceptions.ClientError:
        return None
    cfg = sm.describe_endpoint_config(EndpointConfigName=ep["EndpointConfigName"])
    tags = sm.list_tags(ResourceArn=cfg["EndpointConfigArn"])["Tags"]
    return next((t["Value"] for t in tags if t["Key"] == "ModelPackageArn"), None)


def endpoint_exists() -> bool:
    try:
        sm.describe_endpoint(EndpointName=ENDPOINT)
        return True
    except sm.exceptions.ClientError:
        return False


def smoke_test() -> dict:
    """One inference with a plain grey image. Checks the contract, not accuracy."""
    image = [[[128, 128, 128]] * 224] * 224
    t0 = time.time()
    resp = runtime.invoke_endpoint(EndpointName=ENDPOINT, ContentType="application/json",
                                   Body=json.dumps({"instances": [image]}))
    probs = json.loads(resp["Body"].read())["predictions"][0]
    ok = len(probs) == NUM_CLASSES and abs(sum(probs) - 1.0) < 1e-3
    if not ok:
        raise RuntimeError(f"Smoke test failed: unexpected output {probs}")
    return {"latency_s": round(time.time() - t0, 2), "n_probabilities": len(probs)}


def deploy(package_arn: str, reason: str) -> None:
    if not os.environ.get("SAGEMAKER_ROLE_ARN"):
        sys.exit("Set SAGEMAKER_ROLE_ARN first, e.g. "
                 '$env:SAGEMAKER_ROLE_ARN = "arn:aws:iam::<account>:role/paddy-sagemaker-role"')
    pkg = sm.describe_model_package(ModelPackageName=package_arn)
    if pkg["ModelApprovalStatus"] != "Approved":
        sys.exit(f"Refusing to deploy {package_arn}: status is {pkg['ModelApprovalStatus']}")

    v = version_of(package_arn)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    model_name = f"paddy-cnn-v{v}-{stamp}"
    config_name = f"paddy-cnn-v{v}-{stamp}"
    tags = [{"Key": "ModelPackageArn", "Value": package_arn},
            {"Key": "ModelVersion", "Value": str(v)},
            {"Key": "DeployReason", "Value": reason[:250]}]

    sm.create_model(ModelName=model_name,
                    ExecutionRoleArn=os.environ["SAGEMAKER_ROLE_ARN"],
                    Containers=[{"ModelPackageName": package_arn}], Tags=tags)
    sm.create_endpoint_config(
        EndpointConfigName=config_name, Tags=tags,
        ProductionVariants=[{
            "VariantName": "AllTraffic", "ModelName": model_name,
            # Serverless: no idle cost - pay only while requests run.
            "ServerlessConfig": {"MemorySizeInMB": 4096, "MaxConcurrency": 2},
        }],
    )
    if endpoint_exists():
        sm.update_endpoint(EndpointName=ENDPOINT, EndpointConfigName=config_name)
    else:
        sm.create_endpoint(EndpointName=ENDPOINT, EndpointConfigName=config_name, Tags=tags)

    print(f"Deploying model version {v} to '{ENDPOINT}' ({reason}) ...")
    sm.get_waiter("endpoint_in_service").wait(
        EndpointName=ENDPOINT, WaiterConfig={"Delay": 30, "MaxAttempts": 60})
    verify(expected_arn=package_arn)


def verify(expected_arn: str | None = None) -> None:
    ep = sm.describe_endpoint(EndpointName=ENDPOINT)
    live = live_package_arn()
    result = {"endpoint": ENDPOINT, "status": ep["EndpointStatus"],
              "endpoint_config": ep["EndpointConfigName"],
              "live_model_package": live,
              "live_model_version": version_of(live) if live else None}
    if expected_arn and live != expected_arn:
        sys.exit(f"Verification failed: expected {expected_arn}, live is {live}")
    result["smoke_test"] = smoke_test()
    report = json.dumps(result, indent=2)
    print(report)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write(f"### Deployment verified\n```json\n{report}\n```\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["deploy", "rollback", "verify"])
    p.add_argument("--version", type=int, help="model package version to deploy / roll back to")
    args = p.parse_args()

    if args.action == "verify":
        return verify()

    approved = approved_versions()
    if not approved:
        sys.exit(f"No Approved model versions in group '{GROUP}'.")

    if args.action == "deploy":
        if args.version:
            match = [p for p in approved if p["ModelPackageVersion"] == args.version]
            if not match:
                sys.exit(f"Version {args.version} is not Approved.")
            target = match[0]
        else:
            target = approved[0]
        return deploy(target["ModelPackageArn"], "release")

    # rollback
    live = live_package_arn()
    if not live:
        sys.exit("Nothing is deployed, so there is nothing to roll back.")
    live_v = version_of(live)
    if args.version:
        older = [p for p in approved if p["ModelPackageVersion"] == args.version]
    else:
        older = [p for p in approved if p["ModelPackageVersion"] < live_v]
    if not older:
        sys.exit(f"No earlier Approved version than v{live_v} to roll back to.")
    target = older[0]
    print(f"Rolling back v{live_v} -> v{target['ModelPackageVersion']}")
    deploy(target["ModelPackageArn"], f"rollback from v{live_v}")


if __name__ == "__main__":
    main()
