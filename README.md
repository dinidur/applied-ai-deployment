# Paddy Disease Advice - Applied AI Deployment (AWS)

Continuous assessment, Applied AI Deployment - MSc in Data Science and AI, University of Moratuwa.

A field officer or farmer uploads a paddy leaf photo. A **custom CNN** on a SageMaker
endpoint identifies the disease; a **managed foundation model** (Amazon Bedrock) turns that
label into short, safe field advice. The focus is how the two are deployed, released,
protected and kept reliable - not model accuracy.

| Document | Link |
| --- | --- |
| Project proposal | [`Docs/Project_Proposal.pdf`](Docs/Project_Proposal.pdf) |
| Architecture diagram | [`Docs/architecture.md`](Docs/architecture.md) (also below) |
| Technical decision note (one page) | [`Docs/TECHNICAL_DECISION_NOTE.md`](Docs/TECHNICAL_DECISION_NOTE.md) · [PDF](Docs/Technical_Decision_Note.pdf) |
| Note with evidence screenshots | [`Docs/Technical_Decision_Note_with_Evidence.pdf`](Docs/Technical_Decision_Note_with_Evidence.pdf) |
| Evidence checklist per rubric item | [`Docs/EVIDENCE.md`](Docs/EVIDENCE.md) |
| AWS setup steps | [`Docs/AWS_SETUP.md`](Docs/AWS_SETUP.md) |

## Project proposal

I propose a decision-support prototype for paddy (rice) leaf disease diagnosis in Sri Lanka. The target users are farmers and agricultural extension officers. In the workflow, a user takes a photo of a diseased leaf in the field and submits it, with an optional short note, through an authenticated API. A custom CNN, reused from my earlier project and retrained in an AWS SageMaker pipeline, classifies the leaf into one of ten classes (nine diseases or healthy). A managed foundation model on Amazon Bedrock then turns the predicted label into a short, plain-language explanation and safe, general field-management steps, and tells the user when to contact an extension officer. The CNN is trained on the public Paddy Doctor dataset from Kaggle (10,407 labelled images), and all farmer details used for testing (names, NIC and phone numbers) are fabricated. The prototype will be built on AWS using SageMaker, Bedrock, API Gateway and Lambda. A key failure scenario is a misclassification, for example brown spot predicted as blast. The farmer would then get advice for the wrong disease, could apply the wrong treatment, and might lose time and money while the real disease spreads and reduces yield. To limit this risk, low-confidence predictions will not be sent to the foundation model, and all advice will ask the user to confirm with an extension officer before any chemical treatment.

## Architecture

```mermaid
flowchart LR
  subgraph DEV["Developer / GitHub"]
    GH["GitHub repo"] -->|"push / manual"| CI["ci.yml<br/>unit tests + local gate test"]
    GH -->|"pipeline/** changed"| TRW["train.yml<br/>(OIDC role)"]
    GH -->|"manual: deploy / rollback / verify"| DPW["deploy.yml<br/>(OIDC role, 'production' env)"]
  end

  subgraph TRAIN["SageMaker Pipeline: paddy-cnn-pipeline"]
    S3RAW[("S3<br/>paddy/raw")] --> SPLIT["SplitData<br/>preprocess.py"]
    SPLIT --> TR["TrainCNN<br/>train.py<br/>(MODEL_SOURCE=train)"]
    S3PRE[("S3<br/>paddy/pretrained<br/>MP3 best_cnn.keras")] --> IMP["ImportPretrained<br/>import_model.py<br/>(MODEL_SOURCE=pretrained)"]
    TR --> EV["EvaluateCNN<br/>evaluate.py → evaluation.json"]
    IMP --> EV
    SPLIT -->|test split| EV
    EV --> GATE{"ReleaseGate<br/>macro F1 ≥ 0.75<br/>accuracy ≥ 0.75<br/>min class recall ≥ 0.60"}
    GATE -->|pass| REG["RegisterCNN<br/>PendingManualApproval"]
    GATE -->|fail| FAIL["GateFailed<br/>(nothing registered)"]
  end
  TRW --> SPLIT

  REG --> MR[("Model Registry<br/>group: paddy-cnn<br/>v1, v2, ...")]
  HUMAN(["Reviewer<br/>approve_model.py"]) -->|Approved / Rejected| MR
  DPW -->|"only Approved versions"| MR
  DPW --> EP["SageMaker Serverless Endpoint<br/>paddy-cnn-endpoint<br/>(tagged with model package ARN)"]

  subgraph SERVE["Inference + Foundation model"]
    USER(["Farmer / field officer app"]) -->|"SigV4-signed POST /diagnose"| APIGW["API Gateway<br/>AWS_IAM auth, throttling"]
    APIGW --> L["Lambda handler.py"]
    L -->|"1. classify"| EP
    L -->|"2. redact PII"| PII["regex (NIC, phone, email)<br/>+ Amazon Comprehend"]
    L -->|"3. advice"| BR["Amazon Bedrock<br/>+ Guardrail"]
    L -->|"4. validate + safety check"| OG["output_guard.py"]
    L -.->|"any FM-side failure"| FB["static reviewed advice<br/>fallback.py"]
  end
  L --> CW[("CloudWatch logs<br/>no notes, no images")]
```

Failure paths and details: [`Docs/architecture.md`](Docs/architecture.md).

## Reused vs new

| Reused from my Noob Dev MP3 project | New for this assessment |
| --- | --- |
| CNN architecture (`pipeline/model_def.py` → `build_cnn`) | SageMaker Pipeline with release gate (`pipeline/pipeline.py`) |
| 70/15/15 stratified split, class weights, optimizer/callbacks | Cloud scripts `preprocess.py`, `train.py`, `evaluate.py`, `metrics.py` |
| Disease reference notes (`app/disease_info.py`, from `Frontend/`) | Gate logic + local failure test (`pipeline/gate.py`, `scripts/local_gate_check.py`) |
| Gradio frontend (`Frontend/`) and Flask API (`Backend/`) for local use | Registry approval, separate deploy/rollback workflow (`deploy/`, `.github/workflows/`) |
| Notebook `src/Notebook/` (original training run) | Lambda app: PII redaction, Bedrock + guardrail, output validation, fallback (`app/`) |
| | API Gateway IAM auth (`infra/template.yaml`), tests, docs |

Original MP3 README: [`Docs/MP3_README.md`](Docs/MP3_README.md).

## Repository layout

```
config/gate.json            release thresholds (single source of truth)
pipeline/                   SageMaker pipeline + step scripts
deploy/deploy.py            deploy / rollback / verify (Approved versions only)
app/                        Lambda: classify -> redact PII -> Bedrock -> validate -> respond
infra/                      SAM template (API + Lambda), guardrail script
scripts/                    approve model, call API, local gate check, cleanup
tests/                      pytest - gate, PII, output validation, failure handling
data/synthetic/             fabricated farmer notes (fake NIC / phone / e-mail)
.github/workflows/          ci.yml, train.yml, deploy.yml
Docs/                       architecture, decision note, AWS setup, evidence index
```

## Run locally (no AWS needed)

```bash
python -m venv .venv && .venv\Scripts\activate        # Windows
pip install -r requirements-dev.txt
pytest -q                                                # 27 tests (+1 if TensorFlow installed)

python scripts/local_gate_check.py tests/fixtures/eval_mp3_model.json        # PASS
python scripts/local_gate_check.py tests/fixtures/eval_untrained_model.json  # FAIL -> exit 1
python scripts/local_gate_check.py --untrained                               # real untrained CNN, FAIL
```

## Run on AWS

One-time setup (bucket, roles, Bedrock access, guardrail, GitHub OIDC): [`Docs/AWS_SETUP.md`](Docs/AWS_SETUP.md).

```bash
pip install -r requirements-pipeline.txt
set SAGEMAKER_ROLE_ARN=arn:aws:iam::<acct>:role/<sagemaker-role>
set S3_BUCKET=<your-bucket>

# 1a. Reuse the CNN already trained in MP3 -> evaluate -> gate -> register  (used for submission)
aws s3 cp src/Notebook/best_cnn.keras s3://%S3_BUCKET%/paddy/pretrained/best_cnn.keras
set MODEL_SOURCE=pretrained
python pipeline/pipeline.py --upsert --start --wait
#    ImportPretrained rebuilds the MP3 network and copies its weights, then the SAME evaluation
#    and release gate run on the untouched MP3 test split before anything is registered.

# 1b. Or train from scratch in the pipeline -> evaluate -> gate -> register
set MODEL_SOURCE=train
python pipeline/pipeline.py --upsert --start --wait
#    cheap test run:   --param SamplesPerClass=150 --param Epochs=5
#    gate-failure demo: --param MacroF1Min=0.99      (ends at GateFailed)

# 2. Human approval
python scripts/approve_model.py --list
python scripts/approve_model.py --version 1 --approve --note "Reviewed evaluation.json"

# 3. Release (or run the deploy-model workflow)
python deploy/deploy.py deploy
python deploy/deploy.py verify
python deploy/deploy.py rollback          # previous Approved version

# 4. API
sam build --use-container -t infra/template.yaml
sam deploy --guided --parameter-overrides GuardrailId=<id> GuardrailVersion=<v>
python scripts/call_api.py --url <ApiUrl> --image leaf.jpg --unsigned                       # 403
python scripts/call_api.py --url <ApiUrl> --image leaf.jpg --note-file data/synthetic/notes/01_with_pii.txt

# 5. Clean up
python scripts/cleanup.py --yes && sam delete
```

## Secrets

No credentials are in this repository. Local scripts use your AWS CLI profile; GitHub
Actions uses OIDC role assumption; the Lambda uses its IAM role. `.env` files are git-ignored.

## Notes and limits

- Cost: training uses spot instances; the endpoint is serverless (no idle cost). Delete
  everything with `scripts/cleanup.py` after evidence is captured.
- Serverless endpoints have a cold start. Run `deploy.py verify` just before a demo.
- Comprehend PII detection is English only; Sinhala/Tamil notes rely on the regex layer
  and the Bedrock guardrail.
- `TF_VERSION` in `pipeline/pipeline.py` must exist for both SageMaker training and
  serving images in your region.
