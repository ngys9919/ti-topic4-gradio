from huggingface_hub import HfApi
import io
import os

from dotenv import load_dotenv

# Load token
load_dotenv()
token = os.getenv("HF_TOKEN")

if not token:
    print("Error: HF_TOKEN not found in .env file.")
    exit(1)


username = "ngys9919"
repo_id = f"{username}/vit-beans-trainer"

api = HfApi(token=token)

print(f"Creating/updating Space: {repo_id}")
# Create the Space
api.create_repo(
    repo_id=repo_id,
    repo_type="space",
    space_sdk="gradio",
    exist_ok=True,
)

# Upload app.py (your trainer file)
print("Uploading app.py...")
api.upload_file(
    path_or_fileobj="vit-beans-trainer.py",
    path_in_repo="app.py",
    repo_id=repo_id,
    repo_type="space",
)

# Upload requirements.txt
print("Uploading requirements.txt...")
requirements = b"""torch
torchvision
transformers
datasets
accelerate
scikit-learn
matplotlib
numpy
gradio
Pillow
"""

api.upload_file(
    path_or_fileobj=io.BytesIO(requirements),
    path_in_repo="requirements.txt",
    repo_id=repo_id,
    repo_type="space",
)

print(f"Deployed! Visit: https://huggingface.co/spaces/{repo_id}")
