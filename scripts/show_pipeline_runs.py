"""Print the pipeline's recent executions and every step's result - demo/evidence view.

    python scripts/show_pipeline_runs.py            # last 5 executions
    python scripts/show_pipeline_runs.py --last 10

Same information as the SageMaker Studio Pipelines page, for when Studio is not set up.
"""

import argparse
import os

import boto3

PIPELINE = os.environ.get("PIPELINE_NAME", "paddy-cnn-pipeline")
sm = boto3.client("sagemaker")

p = argparse.ArgumentParser()
p.add_argument("--last", type=int, default=5)
args = p.parse_args()

runs = sm.list_pipeline_executions(PipelineName=PIPELINE, SortBy="CreationTime",
                                   SortOrder="Descending", MaxResults=args.last)
for run in runs["PipelineExecutionSummaries"]:
    arn = run["PipelineExecutionArn"]
    print("=" * 78)
    print(f"Execution {arn.rsplit('/', 1)[-1]}   {run['PipelineExecutionStatus']:<10} "
          f"started {run['StartTime']:%Y-%m-%d %H:%M}")
    steps = sm.list_pipeline_execution_steps(PipelineExecutionArn=arn,
                                             SortOrder="Ascending")["PipelineExecutionSteps"]
    for s in steps:
        print(f"   {s['StepName']:<28} {s['StepStatus']}")
        if s.get("FailureReason"):
            print(f"      reason: {s['FailureReason'][:300]}")
        cond = s.get("Metadata", {}).get("Condition")
        if cond:
            print(f"      gate outcome: {cond.get('Outcome')}")
        reg = s.get("Metadata", {}).get("RegisterModel")
        if reg:
            print(f"      registered: {reg.get('Arn')}")
print("=" * 78)
