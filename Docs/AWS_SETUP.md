# AWS setup (one time)

Region: pick one where your Bedrock model is offered (e.g. `us-east-1`). Use it everywhere.

## 0. Cost guard first
Billing → Budgets → create a **$10 monthly budget** with an e-mail alert.

## 1. S3 bucket + data
```bash
aws s3 mb s3://<your-bucket>
aws s3 cp dataset/train.csv s3://<your-bucket>/paddy/raw/train.csv
aws s3 sync dataset/train_images s3://<your-bucket>/paddy/raw/train_images
```

## 2. SageMaker execution role
IAM → Roles → Create → SageMaker. Attach `AmazonSageMakerFullAccess` and S3 access to
your bucket only. Copy the ARN → `SAGEMAKER_ROLE_ARN`.

Create the model group once:
```bash
aws sagemaker create-model-package-group --model-package-group-name paddy-cnn
```

## 3. Bedrock
Bedrock console → Model access → enable the model in `BEDROCK_MODEL_ID`
(default `amazon.nova-lite-v1:0`; change it in `infra/template.yaml` if you use another).
Then:
```bash
python infra/create_guardrail.py     # note GUARDRAIL_ID and GUARDRAIL_VERSION
```

## 4. GitHub OIDC (no access keys anywhere)
IAM → Identity providers → add `token.actions.githubusercontent.com`, audience `sts.amazonaws.com`.
Create two roles trusted by that provider, limited to your repo
(`repo:<you>/<repo>:*`):

| Role | Used by | Needs |
| --- | --- | --- |
| `AWS_PIPELINE_ROLE_ARN` | train.yml | SageMaker pipeline create/start, `iam:PassRole` on the SageMaker role, S3 bucket |
| `AWS_DEPLOY_ROLE_ARN` | deploy.yml | SageMaker create model / endpoint config / endpoint, describe/list model packages, `sagemaker:InvokeEndpoint`, `iam:PassRole` on the SageMaker role |

GitHub → Settings → Secrets and variables → **Variables** (not secrets - these are not
secret): `AWS_REGION`, `S3_BUCKET`, `SAGEMAKER_ROLE_ARN`, `AWS_PIPELINE_ROLE_ARN`,
`AWS_DEPLOY_ROLE_ARN`. Settings → Environments → `production` → add yourself as required
reviewer.

## 5. API
```bash
sam build --use-container -t infra/template.yaml
sam deploy --guided --parameter-overrides GuardrailId=<id> GuardrailVersion=<v>
```
Attach the output `ApiInvokePolicyArn` to the IAM user you call the API with.

## 6. Clean up after recording evidence
```bash
python scripts/cleanup.py --yes
sam delete
aws s3 rm s3://<your-bucket> --recursive   # optional
```
