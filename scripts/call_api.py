"""Call the deployed API - signed (allowed) or unsigned (must get 403).

    python scripts/call_api.py --url $API_URL --image leaf.jpg --note-file data/synthetic/notes/01_with_pii.txt
    python scripts/call_api.py --url $API_URL --image leaf.jpg --unsigned      # shows 403

Signing uses your normal AWS credentials (aws configure / SSO). Nothing is hard-coded.
"""

import argparse
import base64
import json
from pathlib import Path

import boto3
import requests
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--note", default="")
    p.add_argument("--note-file")
    p.add_argument("--district", default="Gampaha")
    p.add_argument("--unsigned", action="store_true")
    args = p.parse_args()

    note = Path(args.note_file).read_text() if args.note_file else args.note
    body = json.dumps({"image_base64": base64.b64encode(Path(args.image).read_bytes()).decode(),
                       "farmer_note": note, "district": args.district})
    headers = {"Content-Type": "application/json"}

    if not args.unsigned:
        session = boto3.Session()
        req = AWSRequest(method="POST", url=args.url, data=body, headers=headers)
        SigV4Auth(session.get_credentials(), "execute-api", session.region_name).add_auth(req)
        headers = dict(req.headers)

    resp = requests.post(args.url, data=body, headers=headers, timeout=30)
    print("HTTP", resp.status_code)
    try:
        print(json.dumps(resp.json(), indent=2))
    except ValueError:
        print(resp.text)


if __name__ == "__main__":
    main()
