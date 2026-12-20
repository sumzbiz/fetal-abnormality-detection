"""Running the exported ONNX models on cached (already preprocessed) images (no torch).

The cache holds exactly what ``preprocess`` returns, so this equals running the app's pipeline on
the files, minus decoding; scripts/evaluate.py runs the full pipeline on the test files.
"""

from __future__ import annotations

import numpy as np

from fetalscan.preprocess import to_model_input


def run_batches(session, images: np.ndarray, rows: np.ndarray, outputs: list[str], batch: int = 32):
    collected: list[list[np.ndarray]] = [[] for _ in outputs]
    for start in range(0, len(rows), batch):
        x = to_model_input(np.asarray(images[rows[start : start + batch]]))
        for i, out in enumerate(session.run(outputs, {"input": x})):
            collected[i].append(out)
    return [np.concatenate(c) for c in collected]


def session(path, threads: int = 8):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
