#!/usr/bin/env python3
"""Entraîneur OCR vietnamien BiGRU+CTC; l'exécution lance effectivement l'entraînement."""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import PIL
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


HEIGHT = 32
HIDDEN = 128
LR = 0.003
BATCH_SIZE = 8
MAX_EPOCHS = 150
PATIENCE = 35
TIME_LIMIT_SECONDS = 3600


def read_tsv(path):
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split("\t", 1)
        if len(parts) != 2:
            raise ValueError(f"{path}:{line_no}: TSV attendu: chemin<TAB>transcription")
        rows.append((parts[0], unicodedata.normalize("NFC", parts[1])))
    if not rows:
        raise ValueError(f"Aucune ligne dans {path}")
    return rows


class Lines(Dataset):
    def __init__(self, root, rows, alphabet, augment=False):
        self.root, self.rows, self.ids = root, rows, {c: i + 1 for i, c in enumerate(alphabet)}
        self.augment = augment
        self.rng = np.random.default_rng(42)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        rel, text = self.rows[index]
        rel_path = Path(rel)
        candidates = [self.root / rel_path]
        if rel_path.parts[:2] == ("data", "lines_vi"):
            candidates.insert(0, self.root.joinpath(*rel_path.parts[2:]))
        candidates.extend((self.root.parent / rel_path, self.root.parent.parent / rel_path))
        path = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
        with Image.open(path) as im:
            im = im.convert("L")
            width = max(1, int(im.width * HEIGHT / im.height + 0.5))
            im = im.resize((width, HEIGHT), Image.Resampling.BILINEAR)
            arr = 1.0 - (np.asarray(im, dtype=np.float32) / 255.0)
            if self.augment:
                alpha = float(self.rng.uniform(0.85, 1.15))
                beta = float(self.rng.uniform(-0.05, 0.05))
                sigma = float(self.rng.uniform(0.0, 0.03))
                noise = self.rng.normal(0.0, sigma, arr.shape).astype(np.float32)
                arr = np.clip(arr * alpha + beta + noise, 0.0, 1.0)
        missing = sorted(set(text) - self.ids.keys())
        if missing:
            raise ValueError(f"Caractère hors alphabet pour {rel}: {missing!r}")
        return torch.from_numpy(arr).unsqueeze(0), torch.tensor(
            [self.ids[c] for c in text], dtype=torch.long
        ), text


def collate(batch):
    widths = [item[0].shape[-1] for item in batch]
    padded_width = (max(widths) + 3) // 4 * 4
    images = torch.zeros(len(batch), 1, HEIGHT, padded_width)
    labels, lengths, texts = [], [], []
    for i, (image, ids, text) in enumerate(batch):
        images[i, :, :, :image.shape[-1]] = image
        labels.append(ids)
        lengths.append(len(ids))
        texts.append(text)
    return images, torch.cat(labels), torch.tensor(widths), torch.tensor(lengths), texts


class OCR(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
        )
        self.rnn = nn.GRU(64 * (HEIGHT // 4), HIDDEN, bidirectional=True, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(HIDDEN * 2, classes)

    def forward(self, images):
        x = self.cnn(images).permute(0, 3, 1, 2).flatten(2)
        x, _ = self.rnn(x)
        return self.head(self.drop(x)).log_softmax(2)


def decode(log_probs, length, alphabet):
    ids = log_probs[:length].argmax(1).tolist()
    out, previous = [], 0
    for value in ids:
        if value != previous and value != 0:
            out.append(alphabet[value - 1])
        previous = value
    return "".join(out)


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(model, loader, device, alphabet, deadline):
    model.eval()
    c_err = c_tot = w_err = w_tot = 0
    line_cer_sum = 0.0
    preds = []
    with torch.no_grad():
        for images, _, widths, _, texts in loader:
            if time.monotonic() >= deadline:
                raise TimeoutError("Budget de temps atteint pendant l’évaluation")
            out = model(images.to(device)).cpu()
            for i, text in enumerate(texts):
                pred = decode(out[i], int(widths[i]) // 4, alphabet)
                ed = edit_distance(pred, text)
                c_err += ed
                c_tot += len(text)
                l_cer = ed / max(len(text), 1)
                line_cer_sum += l_cer
                rw, pw = text.split(), pred.split()
                w_err += edit_distance(pw, rw)
                w_tot += len(rw)
                preds.append({"ref": text, "pred": pred, "cer": round(l_cer, 6)})
    if time.monotonic() >= deadline:
        raise TimeoutError("Budget de temps atteint pendant l’évaluation")
    n = max(len(preds), 1)
    return c_err / max(c_tot, 1), line_cer_sum / n, w_err / max(w_tot, 1), preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="Dossier contenant train.tsv et val.tsv")
    parser.add_argument("--output-dir", default="/kaggle/working/oel_ocr_vi_run")
    args = parser.parse_args()
    root, output = Path(args.data_dir), Path(args.output_dir)
    if output.exists():
        raise FileExistsError(f"Sortie déjà existante, refus d'écraser: {output}")
    train_rows = read_tsv(root / "train.tsv")
    val_rows = read_tsv(root / "val.tsv")
    alphabet = list(dict.fromkeys(
        c for _, text in train_rows for c in unicodedata.normalize("NFC", text)
    ))
    if not alphabet:
        raise ValueError("Alphabet d'entraînement vide")
    output.mkdir(parents=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metadata = {
        "python": sys.version.split()[0], "torch": torch.__version__,
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "pillow": PIL.__version__, "numpy": np.__version__,
        "train_tsv_sha256": sha256_file(root / "train.tsv"),
        "val_tsv_sha256": sha256_file(root / "val.tsv"),
        "device": str(device), "gpu_count": torch.cuda.device_count(),
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "alphabet_size": len(alphabet), "train_lines": len(train_rows),
        "val_lines": len(val_rows), "height": HEIGHT, "hidden": HIDDEN, "lr": LR,
        "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
        "time_limit_seconds": TIME_LIMIT_SECONDS,
    }
    (output / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    train_ds, val_ds = Lines(root, train_rows, alphabet, augment=True), Lines(root, val_rows, alphabet)
    generator = torch.Generator().manual_seed(42)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=collate, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate)
    model = OCR(len(alphabet) + 1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=8, min_lr=1e-5
    )
    loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)
    best, stale, started = math.inf, 0, time.monotonic()
    log = output / "metrics.jsonl"
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for images, targets, widths, target_lengths, _ in train_loader:
            if time.monotonic() - started >= TIME_LIMIT_SECONDS:
                break
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(images)
            input_lengths = (widths // 4).to(device)
            loss = loss_fn(out.permute(1, 0, 2), targets, input_lengths, target_lengths)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())
        deadline = started + TIME_LIMIT_SECONDS
        if time.monotonic() >= deadline:
            print("Budget atteint avant la validation; CER de cette époque non enregistré.", flush=True)
            break
        try:
            val_cer, val_cer_line, val_wer, val_preds = evaluate(model, val_loader, device, alphabet, deadline)
            train_cer, _, _, _ = evaluate(model, train_loader, device, alphabet, deadline)
        except TimeoutError as exc:
            print(f"{exc}; métriques de cette époque non enregistrées.", flush=True)
            break
        scheduler.step(val_cer)
        record = {"epoch": epoch, "train_loss_sum": round(total_loss, 6), "train_cer": round(train_cer, 6),
                  "val_cer": round(val_cer, 6), "val_cer_line_mean": round(val_cer_line, 6),
                  "val_wer": round(val_wer, 6), "lr": round(optimizer.param_groups[0]["lr"], 8),
                  "elapsed_seconds": round(time.monotonic() - started, 2)}
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if val_cer < best:
            best, stale = val_cer, 0
            torch.save({"model": model.state_dict(), "alphabet": alphabet,
                        "best_val_cer": best, "epoch": epoch}, output / "best.pt")
            (output / "val_best_predictions.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in val_preds) + "\n", encoding="utf-8")
        else:
            stale += 1
        if stale >= PATIENCE or time.monotonic() - started >= TIME_LIMIT_SECONDS:
            break
    print(f"Terminé. Meilleur CER validation={best:.6f}; artefacts={output}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    main()
