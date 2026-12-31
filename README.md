# Paddy Disease Advice - Applied AI Deployment (AWS)

Continuous assessment, Applied AI Deployment - MSc in Data Science and AI, University of Moratuwa.

A field officer or farmer uploads a paddy leaf photo. A **custom CNN** on a SageMaker
endpoint identifies the disease; a **managed foundation model** (Amazon Bedrock) turns that
label into short, safe field advice. The focus is how the two are deployed, released,
protected and kept reliable - not model accuracy.

Architecture diagram: [`Docs/architecture.md`](Docs/architecture.md) ·
Decision note: [`Docs/TECHNICAL_DECISION_NOTE.md`](Docs/TECHNICAL_DECISION_NOTE.md) ·
Evidence: [`Docs/EVIDENCE.md`](Docs/EVIDENCE.md)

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
