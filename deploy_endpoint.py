import sagemaker
from sagemaker.sklearn.model import SKLearnModel

BUCKET="davinaspaceshipbucket123"
MODEL_KEY="spaceship/model.tar.gz"

ENDPOINT_NAME="spaceship-endpoint"

ROLE=sagemaker.get_execution_role()

model = SKLearnModel(
    model_data=f"s3://{BUCKET}/{MODEL_KEY}",
    role=ROLE,
    entry_point="inference.py",
    source_dir="src",
    dependencies=["src"],
    framework_version="1.2-1"
)

predictor = model.deploy(
    initial_instance_count=1,
    instance_type="ml.m5.large",
    endpoint_name=ENDPOINT_NAME
)

print("Deploy selesai")