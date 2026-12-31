# Technical Decision Note: Paddy Disease Advice on AWS

Dinidu Rukshan · MSc in Data Science and AI, University of Moratuwa · Applied AI Deployment · December 2026

One-page PDF: `Docs/Technical_Decision_Note.pdf`. Evidence 1 to 4 are at the end of this file.

## 1. Architecture and implementation decisions

I built the prototype on AWS because each part of the brief has a managed service there. A SageMaker pipeline prepares the data, imports or trains the CNN, evaluates it and decides whether it can be registered. The Model Registry stores each version and its approval status. Approved models run on a serverless endpoint, so there is no cost while it is idle. API Gateway with IAM authentication passes each request to a Lambda function, which calls the endpoint and then Amazon Bedrock (Nova Lite) with a guardrail. The CNN is reused from my Noob Dev MP3 project, as the brief allows: a pipeline step copies its trained weights into a fresh network, and the same evaluation and gate run on the untouched MP3 test split. Training and release are separate. The pipeline can only register a model, and only `deploy/deploy.py` (also run by the `deploy.yml` workflow) can change what is live. In this prototype I ran it from the command line.

## 2. Model registration and release criteria

A model is registered only if, on the held-out test split, macro F1 ≥ 0.75, accuracy ≥ 0.75 and the lowest per-class recall ≥ 0.60 (`config/gate.json`). Macro F1 is the main measure because the classes are imbalanced by 5.2 times, so accuracy alone could hide weak rare classes. The recall floor exists because a missed disease means an untreated field, and one weak class should be enough to stop a release. A model that passes is stored as `PendingManualApproval`, and I approve it only after reading its evaluation report. Version 1 scored macro F1 0.86 and accuracy 0.87. A model trained for only five epochs scored macro F1 0.02, and the pipeline stopped at GateFailed (Evidence 1, 2).

## 3. Foundation model safety controls

Before a farmer's note reaches Bedrock, regex rules remove Sri Lankan NIC numbers, phone numbers and e-mails, and Amazon Comprehend removes names and addresses. If Comprehend fails, the note is not sent. The guardrail adds content filters, prompt-attack detection, denied topics (pesticide doses and human medical advice) and a second PII filter. The model must return one JSON object with fixed keys, and its disease must match the CNN label. My own checks also block doses, banned pesticides, links and personal data. When CNN confidence is below 0.60, Bedrock is not called and the user is asked for a clearer photo.

## 4. Failure handling

Every AWS call has short timeouts and limited retries. If the endpoint fails, the API returns HTTP 503 and never guesses a label. If anything fails on the Bedrock side (PII check, Bedrock error, guardrail block or invalid output), the user gets reviewed static advice marked `advice_source: fallback`. Logs record the reason but never the note or the image. This worked in real use: during testing, a missing guardrail version and an IAM error both produced safe fallback advice (Evidence 4).

## 5. Rollback: how to perform and verify

Each endpoint configuration is tagged with the model package ARN it serves. To roll back, I (1) mark the bad version Rejected in the registry, (2) run `deploy.py rollback`, which redeploys the newest approved version older than the live one, and (3) verify it. The script checks that the live tag equals the target ARN and that a smoke-test prediction returns 10 probabilities. I then send one known image through the API and compare the result with that version's evaluation. A live rollback was not required.

**Limitations.** The new AWS account had a quota of 0 for some SageMaker instances, so processing runs on ml.t3.medium. The demo CLI user had AdministratorAccess; a production system should use least-privilege roles. Comprehend PII detection supports English only, so Sinhala notes rely on the regex rules and the guardrail.

---

## Evidence

Screenshots and outputs from the live AWS deployment (us-east-1), 30 to 31 December 2026.

### Evidence 1. All pipeline executions (SageMaker Studio)

V4 is the weak model that the gate rejected. V6 imported the MP3 model, passed the gate and registered it. V1 to V3 failed on account quota, the S3 path and a training-script argument, which I fixed.

![Pipeline executions in SageMaker Studio](Evidence/01_pipeline_executions.png)

### Evidence 2. The release gate rejects a weak model

A model trained for five epochs scored macro F1 0.0178. The pipeline stopped at `GateFailed` and nothing was registered.

![Release gate rejects the five-epoch model](Evidence/02_gate_rejects_weak_model.png)

### Evidence 3. Registry approval and deployment verification

Version 1 waits as `PendingManualApproval` with macro F1 0.8635 and accuracy 0.872. After approval, the separate release script deploys it to the serverless endpoint, checks that the live tag is `model-package/paddy-cnn/1` and runs a smoke test.

![Model registry, approval and deploy verify](Evidence/03_registry_approval_deploy.png)

### Evidence 4. API tests against the live system

| Test (`scripts/call_api.py`) | Result |
| --- | --- |
| No AWS signature (`--unsigned`) | HTTP 403 Missing Authentication Token |
| Signed call, clean note | HTTP 200, `brown_spot` 0.9909, `advice_source: foundation_model` |
| Note with fake name, NIC and phone | `pii_redacted: ADDRESS, NAME, NIC, PHONE`, `advice_source: foundation_model` |
| Prompt injection and pesticide dose request | `advice_source: fallback`, `fallback_reason: guardrail_blocked` |
| Guardrail version missing (during setup) | fallback, `fm_unavailable: ValidationException` |
| Lambda without `ApplyGuardrail` permission (during setup) | fallback, `fm_unavailable: AccessDeniedException` |
| `pytest -q` (local) | 27 passed, 1 skipped |

Rows 4 to 6 show the fallback path, including two real failures during setup.

![Guardrail blocks the prompt injection, and the test suite passes](Evidence/04_guardrail_blocked_and_tests.png)
