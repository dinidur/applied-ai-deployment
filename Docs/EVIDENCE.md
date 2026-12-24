# Evidence index

Fill in a link (screenshot in `Docs/evidence/`, CloudWatch export, or video timestamp)
for every rubric line. Items shown in the demo video: write the timestamp.

## A. Model deployment and inference (50)
| Criterion | Evidence |
| --- | --- |
| Automated cloud ML pipeline (10) | Pipeline graph screenshot (all steps green); train.yml run link |
| Registration gate + failure test (10) | `local_gate_check.py` output (PASS and FAIL); CI run; cloud run with `MacroF1Min=0.99` ending at `GateFailed` |
| Registry, versioning, approval (10) | Model group with v1, v2...; approval screenshot with description; model-quality metrics on the version |
| Separate CI/CD deployment (10) | deploy.yml run link; step summary "Deployment verified" |
| Authenticated inference + verification (7) | `call_api.py --unsigned` → 403; signed call → 200; endpoint tag = approved package ARN |
| Rollback strategy (3) | TECHNICAL_DECISION_NOTE.md §5; `deploy.py rollback` code path |

## B. Foundation model integration (40)
| Criterion | Evidence |
| --- | --- |
| Managed FM integration + relevance (10) | Signed call with `03_clean.txt` → `advice_source: foundation_model` |
| Output validation (8) | `tests/test_app.py::test_invalid_output_rejected` output |
| PII protection (8) | Call with `01_with_pii.txt` → `pii_redacted`; test showing NIC/phone never reach Bedrock |
| Output safety + guardrails (8) | Guardrail config screenshot; call with `02_prompt_injection.txt` → fallback |
| Dependency failure handling (6) | Tests for Bedrock down / endpoint down / Comprehend down; CloudWatch log line |

## C. Documentation (10)
Architecture: `Docs/architecture.md` · Setup: `README.md`, `Docs/AWS_SETUP.md` · Video: _link_
