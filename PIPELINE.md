# Pipeline Kaggle VI (train_vi.py)

## Périmètre
Expérience PyTorch isolée dans `~/oel-ocr-parity/kaggle_vi/`, distincte de `~/oel-ocr` et des runs CI GitHub (`train-multi.yml`).

## Entrées
- `--data-dir` contenant `train.tsv` (120 lignes) et `val.tsv` (10 lignes) ; `test.tsv` (10 lignes) est exclu.
- Normalisation Unicode NFC ; alphabet dédupliqué depuis `train.tsv` dans l’ordre d’apparition (`0` réservé au blanc CTC).
- Images PNG 1200x80 converties en niveaux de gris, hauteur `32` px (`BILINEAR`), intensité inversée `1 - p` (`f32` dans `[0, 1]`, fond = `0.0`, encre = `1.0`).

## Sorties
- `--output-dir` (défaut `/kaggle/working/oel_ocr_vi_run`, refuse d’écraser un dossier existant) :
  - `run.json` : paramètres, comptages, versions (`python`, `torch`, `cuda`, `cudnn`, `pillow`, `numpy`), matériel (`device`, `gpu_count`, `gpu_names`) et empreintes `train_tsv_sha256` / `val_tsv_sha256`.
  - `metrics.jsonl` : par époque (`epoch`, `train_loss_sum`, `train_cer`, `val_cer`, `val_cer_line_mean`, `val_wer`, `elapsed_seconds`).
  - `best.pt` : état du modèle, alphabet, `best_val_cer` et `epoch`.
  - `val_best_predictions.jsonl` : prédictions brutes (`ref`, `pred`, `cer`) du meilleur checkpoint sur `val.tsv`.

## Paramètres, architecture et reproductibilité
- `HEIGHT=32`, `HIDDEN=128`, `LR=0.003` (Adam), `BATCH_SIZE=8`, `MAX_EPOCHS=150`, `PATIENCE=35`, `TIME_LIMIT_SECONDS=3600`.
- Déterminisme : graines `42` (`random`, `numpy`, `torch`, `torch.cuda`), `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, `use_deterministic_algorithms(True, warn_only=True)`.
- Modèle : `Conv2d(1,32,3)` + `ReLU` + `MaxPool2d(2,2)` + `Conv2d(32,64,3)` + `ReLU` + `MaxPool2d(2,2)` + `GRU(512, 128, bidirectional=True)` + `Dropout(0.2)` (entraînement) + `Linear(256, classes)` + `CTCLoss(blank=0)`.
- Scheduler & augmentation (`run_11`/`run_12`) : `ReduceLROnPlateau(mode="min", factor=0.5, patience=8, min_lr=1e-5)` et augmentation légère à la volée sur `train_ds` (contraste `0.85..1.15`, luminosité `-0.05..0.05`, bruit gaussien `sigma <= 0.03`).

## Métriques
- `train_loss_sum`, `train_cer`, `val_cer` (micro-moyenne `errors / max(chars, 1)`), `val_cer_line_mean` (moyenne des CER par ligne, comparable à `oel-ocr1`) et `val_wer` (décodage glouton).

## Écarts documentés avec `oel-ocr1`
- Architecture : historique = fenêtres 12x32 sans CNN (`oel-ocr1` initial) ; évolution validée (commit `064f6db`) = CNN 2D + BiGRU alignés entre `train_vi.py` et `oel-ocr1` (`OEL2_MAGIC`), avec réordonnancement des portes GRU `(r, z, n)` → `(z, r, n)` lors de l'export `.pt` → `.bin`.
- Prétraitement : `BILINEAR` avec inversion `1 - p` vs `Triangle` avec inversion `1 - p`.
- Décodage : glouton (`train_vi.py`) vs faisceau avec pénalités (`oel-ocr1`).

## Plan de validation
1. Aucun entraînement sans plan bref et confirmation explicite.
2. Sélection du meilleur checkpoint `best.pt` uniquement sur `val_cer` (`PATIENCE=35`).
3. Vérifier sur `val` l’absence d’effondrement CTC, la baisse de `val_cer`/`val_wer` et les traces `val_best_predictions.jsonl` avant toute évaluation finale unique sur `test.tsv`.
4. Les résultats sur ce corpus synthétique ne démontrent pas la généralisation sur documents réels.
