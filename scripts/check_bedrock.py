"""Quick Bedrock check: is the model reachable, and does the guardrail version exist?

    python scripts/check_bedrock.py --guardrail-id <id> --guardrail-version 1

Calls the same Converse API the Lambda uses, first without and then with the guardrail,
and prints the full AWS error message if a call fails.
"""

import argparse

import boto3

p = argparse.ArgumentParser()
p.add_argument("--model-id", default="amazon.nova-lite-v1:0")
p.add_argument("--guardrail-id")
p.add_argument("--guardrail-version", default="1")
args = p.parse_args()

client = boto3.client("bedrock-runtime")
messages = [{"role": "user", "content": [{"text": "Say hello in five words."}]}]

tests = [("model only", {})]
if args.guardrail_id:
    tests.append(("model + guardrail", {"guardrailConfig": {
        "guardrailIdentifier": args.guardrail_id, "guardrailVersion": args.guardrail_version}}))

for name, extra in tests:
    try:
        resp = client.converse(modelId=args.model_id, messages=messages, **extra)
        text = resp["output"]["message"]["content"][0]["text"]
        print(f"[OK]   {name}: stopReason={resp['stopReason']} -> {text!r}")
    except Exception as exc:
        print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
