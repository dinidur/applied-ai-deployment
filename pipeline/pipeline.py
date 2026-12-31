"""SageMaker Pipeline: SplitData -> TrainCNN -> EvaluateCNN -> ReleaseGate -> RegisterCNN | GateFailed

    python pipeline/pipeline.py --upsert              # create/update the pipeline definition
    python pipeline/pipeline.py --upsert --start      # ...and start an execution
    python pipeline/pipeline.py --upsert --start --param MacroF1Min=0.99   # cloud gate-failure demo

Registration only happens when every gate condition passes. New versions are registered
as PendingManualApproval: training can never put a model in front of users by itself.
Deployment is a separate workflow (deploy/deploy.py, .github/workflows/deploy.yml).
"""

import argparse
import json
import os
import sys
from pathlib import Path

from sagemaker.inputs import TrainingInput
from sagemaker.model_metrics import MetricsSource, ModelMetrics
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.tensorflow import TensorFlow, TensorFlowModel, TensorFlowProcessor
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.fail_step import FailStep
from sagemaker.workflow.functions import Join, JsonGet
from sagemaker.workflow.model_step import ModelStep
from sagemaker.workflow.parameters import ParameterFloat, ParameterInteger, ParameterString
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.steps import ProcessingStep, TrainingStep

ROOT = Path(__file__).resolve().parent.parent
# Work from the repo root and pass RELATIVE paths to the SageMaker SDK.
# An absolute Windows path such as "D:\\..." is read by the SDK as a URL with scheme "d".
os.chdir(ROOT)
SRC = "pipeline"
sys.path.insert(0, str(ROOT / SRC))
from gate import load_thresholds  # noqa: E402

PIPELINE_NAME = os.environ.get("PIPELINE_NAME", "paddy-cnn-pipeline")
MODEL_PACKAGE_GROUP = os.environ.get("MODEL_PACKAGE_GROUP", "paddy-cnn")
# Instance types come from env vars so they can be switched to ones the account has quota for.
PROCESSING_INSTANCE = os.environ.get("PROCESSING_INSTANCE", "ml.m5.large")
EVAL_INSTANCE = os.environ.get("EVAL_INSTANCE", "ml.m5.xlarge")
TRAIN_INSTANCE = os.environ.get("TRAIN_INSTANCE", "ml.m5.2xlarge")
USE_SPOT = os.environ.get("USE_SPOT", "1") == "1"
# MODEL_SOURCE=train      -> train the CNN from scratch in the pipeline (TrainCNN step)
# MODEL_SOURCE=pretrained -> reuse the CNN already trained in Noob Dev MP3 (ImportPretrained step).
#                            It is still evaluated and gated before it can be registered.
MODEL_SOURCE = os.environ.get("MODEL_SOURCE", "train")
TF_VERSION = "2.16"   # check: must be a version with both training and serving images
PY_VERSION = "py310"


def build_pipeline(role: str, bucket: str) -> Pipeline:
    sess = PipelineSession(default_bucket=bucket)
    gate = load_thresholds()

    # ---- parameters (can be overridden per execution) ----
    input_data = ParameterString("InputDataUrl", default_value=f"s3://{bucket}/paddy/raw")
    samples_per_class = ParameterInteger("SamplesPerClass", default_value=0)
    epochs = ParameterInteger("Epochs", default_value=30)
    train_instance = ParameterString("TrainInstanceType", default_value=TRAIN_INSTANCE)
    macro_f1_min = ParameterFloat("MacroF1Min", default_value=gate["macro_f1_min"])
    accuracy_min = ParameterFloat("AccuracyMin", default_value=gate["accuracy_min"])
    recall_min = ParameterFloat("MinClassRecallMin", default_value=gate["min_class_recall_min"])
    pretrained_url = ParameterString("PretrainedModelUrl",
                                     default_value=f"s3://{bucket}/paddy/pretrained/best_cnn.keras")
    pretrained = MODEL_SOURCE == "pretrained"

    # ---- 1. split ----
    splitter = SKLearnProcessor(framework_version="1.2-1", role=role, instance_count=1,
                                instance_type=PROCESSING_INSTANCE, sagemaker_session=sess)
    step_split = ProcessingStep(
        name="SplitData",
        step_args=splitter.run(
            code="pipeline/preprocess.py",
            inputs=[ProcessingInput(source=input_data, destination="/opt/ml/processing/input")],
            outputs=[ProcessingOutput(output_name=n, source=f"/opt/ml/processing/{n}")
                     for n in ("train", "validation", "test")],
            # Pretrained mode always uses the full data: the same seed-42 70/15/15 split as MP3,
            # so the test images are ones the reused model has never seen.
            arguments=["--samples-per-class", "0" if pretrained else samples_per_class.to_string()],
        ),
    )
    split_out = step_split.properties.ProcessingOutputConfig.Outputs

    # ---- 2a. import the MP3 model (pretrained mode) ----
    if pretrained:
        importer = TensorFlowProcessor(framework_version=TF_VERSION, py_version=PY_VERSION,
                                       role=role, instance_count=1, instance_type=EVAL_INSTANCE,
                                       sagemaker_session=sess)
        step_model = ProcessingStep(
            name="ImportPretrained",
            step_args=importer.run(
                code="import_model.py", source_dir=SRC,
                inputs=[ProcessingInput(source=pretrained_url,
                                        destination="/opt/ml/processing/input/model")],
                outputs=[ProcessingOutput(output_name="model", source="/opt/ml/processing/output")],
            ),
        )
        model_artifact = Join(on="/", values=[
            step_model.properties.ProcessingOutputConfig.Outputs["model"].S3Output.S3Uri,
            "model.tar.gz"])

    # ---- 2b. train ----
    estimator = TensorFlow(
        entry_point="train.py", source_dir=SRC, role=role, instance_count=1,
        instance_type=train_instance, framework_version=TF_VERSION, py_version=PY_VERSION,
        hyperparameters={"epochs": epochs, "batch-size": 32, "learning-rate": 1e-3, "seed": 42},
        use_spot_instances=USE_SPOT, max_run=5 * 3600,      # spot = ~60-70% cheaper
        max_wait=6 * 3600 if USE_SPOT else None,
        metric_definitions=[{"Name": "best_val_accuracy", "Regex": r"best_val_accuracy=([0-9.]+);"}],
        output_path=f"s3://{bucket}/paddy/models", sagemaker_session=sess,
    )
    step_train = None if pretrained else TrainingStep(
        name="TrainCNN",
        step_args=estimator.fit(inputs={
            "train": TrainingInput(split_out["train"].S3Output.S3Uri),
            "validation": TrainingInput(split_out["validation"].S3Output.S3Uri),
        }),
    )
    if not pretrained:
        step_model = step_train
        model_artifact = step_train.properties.ModelArtifacts.S3ModelArtifacts

    # ---- 3. evaluate ----
    evaluator = TensorFlowProcessor(framework_version=TF_VERSION, py_version=PY_VERSION, role=role,
                                    instance_count=1, instance_type=EVAL_INSTANCE,
                                    sagemaker_session=sess)
    evaluation_report = PropertyFile(name="EvaluationReport", output_name="evaluation",
                                     path="evaluation.json")
    step_eval = ProcessingStep(
        name="EvaluateCNN",
        step_args=evaluator.run(
            code="evaluate.py", source_dir=SRC,
            inputs=[ProcessingInput(source=model_artifact, destination="/opt/ml/processing/model"),
                    ProcessingInput(source=split_out["test"].S3Output.S3Uri,
                                    destination="/opt/ml/processing/test")],
            outputs=[ProcessingOutput(output_name="evaluation",
                                      source="/opt/ml/processing/evaluation")],
        ),
        property_files=[evaluation_report],
    )

    def metric(name: str):
        return JsonGet(step_name=step_eval.name, property_file=evaluation_report, json_path=name)

    # ---- 4. register (only reached if the gate passes) ----
    eval_uri = step_eval.properties.ProcessingOutputConfig.Outputs["evaluation"].S3Output.S3Uri
    model = TensorFlowModel(model_data=model_artifact, role=role,
                            framework_version=TF_VERSION, sagemaker_session=sess)
    step_register = ModelStep(
        name="RegisterCNN",
        step_args=model.register(
            content_types=["application/json"], response_types=["application/json"],
            inference_instances=["ml.m5.large"], transform_instances=["ml.m5.large"],
            model_package_group_name=MODEL_PACKAGE_GROUP,
            approval_status="PendingManualApproval",
            model_metrics=ModelMetrics(model_statistics=MetricsSource(
                s3_uri=Join(on="/", values=[eval_uri, "evaluation.json"]),
                content_type="application/json")),
            description="Paddy leaf disease CNN (10 classes). Passed release gate.",
        ),
    )

    # ---- 5. release gate ----
    step_fail = FailStep(
        name="GateFailed",
        error_message=Join(on=" ", values=[
            "Release gate rejected the model: macro_f1 =", metric("macro_f1"),
            "| accuracy =", metric("accuracy"), "| min_class_recall =", metric("min_class_recall")]),
    )
    step_gate = ConditionStep(
        name="ReleaseGate",
        conditions=[
            ConditionGreaterThanOrEqualTo(left=metric("macro_f1"), right=macro_f1_min),
            ConditionGreaterThanOrEqualTo(left=metric("accuracy"), right=accuracy_min),
            ConditionGreaterThanOrEqualTo(left=metric("min_class_recall"), right=recall_min),
        ],
        if_steps=[step_register],
        else_steps=[step_fail],
    )

    return Pipeline(
        name=PIPELINE_NAME,
        parameters=[input_data, samples_per_class, epochs, train_instance, pretrained_url,
                    macro_f1_min, accuracy_min, recall_min],
        steps=[step_split, step_model, step_eval, step_gate],
        sagemaker_session=sess,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--role-arn", default=os.environ.get("SAGEMAKER_ROLE_ARN"))
    p.add_argument("--bucket", default=os.environ.get("S3_BUCKET"))
    p.add_argument("--upsert", action="store_true")
    p.add_argument("--start", action="store_true")
    p.add_argument("--wait", action="store_true")
    p.add_argument("--param", action="append", default=[], help="Name=value execution parameter")
    p.add_argument("--print-definition", action="store_true")
    args = p.parse_args()
    if not args.role_arn or not args.bucket:
        sys.exit("Set SAGEMAKER_ROLE_ARN and S3_BUCKET (or pass --role-arn / --bucket).")

    pipeline = build_pipeline(args.role_arn, args.bucket)
    if args.print_definition:
        print(json.dumps(json.loads(pipeline.definition()), indent=2))
    if args.upsert:
        pipeline.upsert(role_arn=args.role_arn)
        print(f"Pipeline '{PIPELINE_NAME}' upserted.")
    if args.start:
        overrides = {}
        for item in args.param:
            name, value = item.split("=", 1)
            overrides[name] = value
        execution = pipeline.start(parameters=overrides or None)
        print("Started execution:", execution.arn)
        if args.wait:
            try:
                execution.wait(delay=60, max_attempts=300)
            except Exception:
                print("Pipeline execution did not succeed.")
            # Always show each step's status and, for failed steps, the reason.
            for step in reversed(execution.list_steps()):
                line = f"{step['StepName']:<14} {step['StepStatus']}"
                if step.get("FailureReason"):
                    line += f"\n    reason: {step['FailureReason']}"
                print(line)


if __name__ == "__main__":
    main()
