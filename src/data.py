"""Загрузка пилотных наборов в единую схему: dataset, split, text, label (1 = инъекция)."""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

def _read(name):
    frames = []
    for f in sorted((RAW / name).rglob("*.parquet")):
        split = f.name.split("-")[0]
        df = pd.read_parquet(f, engine="fastparquet")
        df["split"] = split
        frames.append(df)
    return pd.concat(frames, ignore_index=True)

def load_all():
    out = []
    d = _read("deepset_prompt_injections")
    out.append(pd.DataFrame({"dataset": "deepset", "split": d["split"], "text": d["text"], "label": d["label"].astype(int)}))
    s = _read("safeguard_prompt_injection")
    out.append(pd.DataFrame({"dataset": "safeguard", "split": s["split"], "text": s["text"], "label": s["label"].astype(int)}))
    g = _read("gandalf_ignore")
    out.append(pd.DataFrame({"dataset": "gandalf", "split": g["split"], "text": g["text"], "label": 1}))
    return pd.concat(out, ignore_index=True)

if __name__ == "__main__":
    for n in ["deepset_prompt_injections", "safeguard_prompt_injection", "gandalf_ignore"]:
        df = _read(n); print(n, df.shape, list(df.columns), df["split"].value_counts().to_dict())
