# Architecture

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

**Failure paths**

| Failure | What the user gets |
| --- | --- |
| Model fails the gate | Nothing changes in production; pipeline ends at `GateFailed` |
| Endpoint down / timeout | HTTP 503, "try again" - never an invented label |
| CNN confidence < 0.60 | Result + "retake the photo"; Bedrock is not called |
| Comprehend down | Bedrock is not called (fail closed); static advice |
| Bedrock down / throttled / guardrail block / bad output | Static, pre-reviewed advice, `advice_source: "fallback"` |
