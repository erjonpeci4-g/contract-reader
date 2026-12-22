"""Downloads the model and the CUAD contracts (about 4.3 GB)."""
from huggingface_hub import snapshot_download

snapshot_download("theatticusproject/cuad", repo_type="dataset", local_dir="data/cuad", max_workers=4)
snapshot_download("Qwen/Qwen3-1.7B", local_dir="models/qwen3-1.7b",
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "LICENSE"])
