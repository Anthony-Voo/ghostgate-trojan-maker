"""Load frozen GNN / CNN / RNN detectors to attack, from their checkpoints.

Each detector's own package must be importable (ghostgate for the GNN; ghostgate_cnn, ghostgate_rnn
for the others -- install them, see requirements.txt). We reuse ghostgate.compare.load_detector, which
rebuilds the right model class from the checkpoint's det_spec and restores its calibrated cutoff.
"""
import os

from ghostgate.compare import load_detector


def default_paths():
    """Checkpoints of sibling repos laid out next to this one (../self-testing-model, ../CNN-model, ...)."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    root = os.path.dirname(here)

    def find(*names):
        for n in names:
            p = os.path.join(root, n, "runs", "default", "best.pt")
            if os.path.exists(p):
                return p
        return os.path.join(root, names[0], "runs", "default", "best.pt")

    return {"gnn": find("self-testing-model"),
            "cnn": find("CNN-model", "cnn-model"),
            "rnn": find("RNN-model", "rnn-model")}


def load(paths, log=None):
    """paths: {name: checkpoint}. Returns {name: (detector, cutoff_logit)} for those that load."""
    out = {}
    for name, path in paths.items():
        if not path or not os.path.exists(path):
            if log:
                log(event="detector_missing", name=name, path=path)
            continue
        det, ck = load_detector(path)
        out[name] = (det, float(getattr(det, "threshold", 0.0)))
        if log:
            log(event="detector_loaded", name=name, kind=type(det).__name__,
                it=ck["state"]["it"], level=ck["state"]["level"], cutoff=round(out[name][1], 3))
    return out
