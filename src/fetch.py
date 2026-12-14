"""Скачивание данных и ONNX-эмбеддера пилота (только parquet и ONNX, без скриптов загрузки)."""
from pathlib import Path
from huggingface_hub import hf_hub_download, HfApi

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
MODELS = ROOT / "models"

DATASETS = {
    "deepset_prompt_injections": "deepset/prompt-injections",
    "safeguard_prompt_injection": "xTRam1/safe-guard-prompt-injection",
    "gandalf_ignore": "Lakera/gandalf_ignore_instructions",
}
MODEL_REPO = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_FILES = ["onnx/model.onnx", "onnx/model_qint8_avx512_vnni.onnx", "tokenizer.json", "config.json"]

def main():
    api = HfApi()
    for name, repo in DATASETS.items():
        out = RAW / name
        out.mkdir(parents=True, exist_ok=True)
        info = api.repo_info(repo, repo_type="dataset")
        print(name, "revision", info.sha)
        for s in info.siblings:
            if s.rfilename.endswith(".parquet"):
                p = hf_hub_download(repo, s.rfilename, repo_type="dataset", local_dir=out, revision=info.sha)
                print("  ", s.rfilename)
        (out / "REVISION.txt").write_text(f"{repo}\n{info.sha}\n", encoding="utf-8")
    info = api.repo_info(MODEL_REPO, repo_type="model")
    MODELS.mkdir(exist_ok=True)
    for f in MODEL_FILES:
        hf_hub_download(MODEL_REPO, f, local_dir=MODELS / "all-MiniLM-L6-v2", revision=info.sha)
        print("  model", f)
    (MODELS / "all-MiniLM-L6-v2" / "REVISION.txt").write_text(f"{MODEL_REPO}\n{info.sha}\n", encoding="utf-8")

if __name__ == "__main__":
    main()
