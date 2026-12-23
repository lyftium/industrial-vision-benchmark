"""Train on monocrystalline cells and test on polycrystalline cells."""

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from torchvision.transforms import Compose, Normalize, Resize, ToTensor


def counts(labels, scores, threshold):
    selected = scores >= threshold
    return [int(sum(selected & (labels == k))) for k in (1, 0)]


def run(root):
    torch.set_num_threads(3)
    rows = []
    seen = set()
    for line in (root / "labels.csv").read_text().splitlines():
        name, probability, kind = line.split()
        with Image.open(root / name) as im:
            gray = im.convert("L")
            digest = hashlib.sha256(gray.tobytes()).digest()
            if digest in seen:
                raise ValueError("Repeated image, review split before running")
            seen.add(digest)
        if float(probability) in (0, 1):
            rows.append((name, int(float(probability)), kind))
    labels = np.array([r[1] for r in rows])
    mono = np.array([r[2] == "mono" for r in rows])
    train, val = train_test_split(
        np.flatnonzero(mono), test_size=0.2, random_state=42, stratify=labels[mono]
    )
    test = np.flatnonzero(~mono)
    report = {
        "unique": len(seen),
        "excluded": len(seen) - len(rows),
        "splits": {
            key: np.bincount(labels[ix]).tolist()
            for key, ix in zip(
                ("train", "validation", "test"), (train, val, test), strict=True
            )
        },
        "runs": {},
    }
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    model.classifier = torch.nn.Identity()
    model.eval()
    samples = {}
    for size in (96, 224):
        transform = Compose(
            [
                Resize((size, size), antialias=True),
                ToTensor(),
                Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        features = []
        for start in range(0, len(rows), 32):
            batch = []
            for name, _, _ in rows[start : start + 32]:
                with Image.open(root / name) as im:
                    batch.append(transform(im.convert("RGB")))
            features.append(model(torch.stack(batch)).numpy())
        samples[size] = batch[0].unsqueeze(0)
        x = np.concatenate(features).astype(float)
        head = make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000, C=1),
        )
        head.fit(x[train], labels[train])
        validation = head.predict_proba(x[val])[:, 1]
        grid = np.arange(101) / 100
        target = 0.9 * sum(labels[val])
        cutoff = max(
            i
            for i, t in enumerate(grid)
            if counts(labels[val], validation, t)[0] >= target
        )
        scores = head.predict_proba(x[test])[:, 1]
        report["runs"][str(size)] = {
            "cutoff_pct": cutoff,
            "validation_counts": counts(labels[val], validation, grid[cutoff]),
            "ap": round(float(average_precision_score(labels[test], scores)), 6),
            "curve": [counts(labels[test], scores, t) for t in grid],
        }
        print(size, cutoff, report["runs"][str(size)]["curve"][cutoff], flush=True)
    times = {key: [] for key in samples}
    for i in range(220):
        for size in list(samples)[:: 1 if i % 2 else -1]:
            start = perf_counter()
            model(samples[size])
            if i >= 20:
                times[size].append(round(1000 * (perf_counter() - start), 4))
    for size in samples:
        report["runs"][str(size)]["encoder_ms"] = times[size]
    Path("results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with torch.inference_mode():
        run(Path(sys.argv[1]))
