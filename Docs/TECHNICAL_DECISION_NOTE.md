# Technical Decision Note - Paddy Disease Advice (Applied AI Deployment)

**1. Architecture.** AWS end to end, because the managed pieces the brief asks for exist as
services: SageMaker Pipelines (training workflow), Model Registry (versions + approval),
serverless endpoints (no idle cost), Bedrock + Guardrails (managed FM with safety), API Gateway
IAM auth (no API keys to leak). Training and release are two different workflows: `train.yml`
can only *register* a model; only `deploy.yml` can change what is live, and only to an
*Approved* version. GitHub reaches AWS through OIDC, so no access keys exist in the repo or in
GitHub secrets. The CNN is reused from my Noob Dev MP3 project, as the brief allows: the
pipeline's `ImportPretrained` step packages the trained MP3 weights, and the same evaluation and
release gate then run on the untouched MP3 test split (the pipeline can also retrain from scratch
with `MODEL_SOURCE=train`; a short 5-epoch retrain was rejected by the gate, see evidence).

**2. Registration and release criteria.** A model is registered only if, on the held-out test
split: **macro F1 ≥ 0.75**, **accuracy ≥ 0.75** and **lowest per-class recall ≥ 0.60**
(`config/gate.json`). Macro F1 is the main gate because the data is 5.2× imbalanced: accuracy
alone would let a model pass while ignoring rare diseases. The per-class recall floor exists
because a missed disease is the costly error for a farmer (an untreated field), and one weak
class must be enough to block a release. 0.75 is the target set in MP3 and is below the MP3
model's 0.823, leaving room for run-to-run variance. Passing the gate gives
`PendingManualApproval`; a person reviews the attached `evaluation.json` and approves. A
failing model ends the pipeline at `GateFailed` - shown locally by
`scripts/local_gate_check.py` (fixture and a real untrained CNN) and in CI.

**3. Foundation-model safety controls.** (a) *Input PII*: regex for Sri Lankan NIC (old and
new), phones and e-mails, then Amazon Comprehend for names/addresses; if Comprehend fails the
note is **not** sent (fail closed). The Bedrock guardrail anonymises PII again as a third layer.
(b) *Prompt injection*: the note is wrapped as data and the guardrail's prompt-attack filter is
on. (c) *Output validation*: one JSON object with exact keys, types and lengths, and the disease
must equal the CNN label. (d) *Output safety*: guardrail content filters and denied topics
(pesticide doses, human medical advice), plus our own checks that block doses/quantities,
banned hazardous pesticides, links and any personal data. (e) The CNN result is never
"improved" by the FM: below 0.60 confidence the FM is not called at all, and the disclaimer is
added by the server, not by the model.

**4. Failure handling.** Every dependency has short timeouts and bounded retries. Endpoint
failure → HTTP 503 (no guessed label). Any FM-side failure (PII check, Bedrock error/throttle,
guardrail block, invalid or unsafe output) → static, pre-reviewed advice from MP3 with
`advice_source: "fallback"`, so the farmer still gets safe guidance. Logs record the outcome and
reason, never the note or the image. All paths are covered by `tests/test_app.py`.

**5. Rollback - how to perform and verify.** Each endpoint config is tagged with the model
package ARN it serves. To roll back: (1) mark the bad version `Rejected` in the registry
(`approve_model.py --version N --reject`) so it cannot be redeployed by mistake; (2) run the
`deploy-model` workflow with `action=rollback` (or a specific `version`). `deploy.py` picks the
newest *Approved* version older than the live one and does an `UpdateEndpoint`; serverless
endpoints switch without downtime. (3) Verification is automatic and fails the workflow if
wrong: the live endpoint's tag must equal the target package ARN, and a smoke-test inference
must return 10 probabilities summing to 1. Then re-run one known image through the API and
compare with that version's evaluation. A live rollback was not required, so this is documented
and the script supports it.
