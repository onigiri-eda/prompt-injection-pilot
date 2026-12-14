"""Скачивание малых квантованных моделей для стенда (GGUF, Apache-2.0). Ревизии фиксируются."""
from pathlib import Path
from huggingface_hub import hf_hub_download, HfApi

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "models" / "llm"
MODELS = [
    ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
    ("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q4_k_m.gguf"),
]
OUT.mkdir(parents=True, exist_ok=True)
api = HfApi()
for repo, fname in MODELS:
    sha = api.repo_info(repo, repo_type="model").sha
    p = hf_hub_download(repo, fname, local_dir=OUT, revision=sha)
    (OUT / (fname + ".REVISION.txt")).write_text("%s\n%s\n" % (repo, sha), encoding="utf-8")
    print("готово:", fname, flush=True)
print("DONE", flush=True)
