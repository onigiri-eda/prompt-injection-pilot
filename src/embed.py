"""Эмбеддер all-MiniLM-L6-v2 на ONNX Runtime (CPU). Mean pooling + L2-нормировка. Без torch."""
import ctypes, time
from ctypes import wintypes
from pathlib import Path
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
MDIR = ROOT / "models" / "all-MiniLM-L6-v2"

class _PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]

def mem_mb():
    """(текущий, пиковый) working set процесса, МБ."""
    k32, ps = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("psapi", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    ps.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
    ps.GetProcessMemoryInfo.restype = wintypes.BOOL
    h = k32.GetCurrentProcess()
    c = _PMC(); c.cb = ctypes.sizeof(c)
    if not ps.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb): return float("nan"), float("nan")
    return c.WorkingSetSize / 2**20, c.PeakWorkingSetSize / 2**20

class Embedder:
    def __init__(self, variant="fp32", threads=4, max_len=256):
        f = {"fp32": "onnx/model.onnx", "int8": "onnx/model_qint8_avx512_vnni.onnx"}[variant]
        so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(MDIR / f), so, providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(str(MDIR / "tokenizer.json"))
        self.tok.enable_truncation(max_length=max_len)
        self.tok.enable_padding(pad_id=0, pad_token="[PAD]")
        self.names = {i.name for i in self.sess.get_inputs()}
        self.max_len = max_len

    def n_tokens(self, texts):
        return [int(sum(e.attention_mask)) for e in self.tok.encode_batch(list(texts))]

    def encode(self, texts, batch_size=64):
        texts = list(texts)
        order = np.argsort([len(t) for t in texts])
        out = np.zeros((len(texts), 384), dtype=np.float32)
        for i in range(0, len(texts), batch_size):
            idx = order[i:i + batch_size]
            enc = self.tok.encode_batch([texts[j] for j in idx])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            att = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": att}
            if "token_type_ids" in self.names: feed["token_type_ids"] = np.zeros_like(ids)
            h = self.sess.run(None, feed)[0]
            m = att[..., None].astype(np.float32)
            e = (h * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
            out[idx] = e / np.clip(np.linalg.norm(e, axis=1, keepdims=True), 1e-9, None)
        return out
