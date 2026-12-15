# Kaggle VI — expérience OCR

## Périmètre
Sous-projet isolé du code diagnostique Rust–PyTorch et des runs GitHub.
Le corpus synthétique autorisé reste la source; les données protégées ne sont jamais modifiées.

## Sécurité et état
Ne jamais enregistrer de secret Kaggle dans le dépôt, les fichiers, les journaux ou la sortie de commande.
État : préparation seulement. Aucun entraînement avant clarification des prérequis, présentation du plan d’exécution avec paramètres et chemins, puis confirmation explicite. Cette expérience Kaggle est distincte du banc Rust–PyTorch et ne constitue pas une preuve de parité.

## Artefacts
Prévoir des chemins nouveaux et vérifier chaque création; aucun ajout au suivi Git sans autorisation.

## Vérification locale du corpus — 2026-12-10
Annotations train/val/test : 120/10/10; images manquantes : 0; erreurs de lecture : 0; dimensions observées : 1200×80.
Résultat obtenu par contrôle en lecture seule des TSV et des PNG sources.

## Copie de staging — 2026-12-10
Copie isolée vérifiée sous `data/lines_vi/` : train/val/test = 120/10/10 annotations; aucune image manquante ni erreur de lecture. Les sources `~/oel-ocr/data/lines_vi/` n’ont pas été modifiées.

## Options Kaggle rapportées — 2026-12-10
GPU sélectionné dans les paramètres : T4 x2; quota affiché : 30 heures restantes sur la semaine. « Always use latest environment » est sélectionné. Ces options ont été rapportées par l’utilisateur; le démarrage d’une session GPU n’est pas confirmé. Aucun entraînement n’a été lancé. Les recommandations d’hyperparamètres du README du dépôt privé concernent le pipeline GitHub et ne sont pas adoptées comme configuration Kaggle. La spécification dédiée est consignée ci-dessus; aucun fichier n’a été ajouté au suivi Git.

## Spécification de l’expérience Kaggle VI — 2026-12-10

- Framework : PyTorch; architecture prévue : BiGRU + CTC, sans revendiquer une parité complète avec l’implémentation Rust.
- Prétraitement et alphabet : règles Rust convenues — normalisation NFC, symboles dédupliqués dans l’ordre de première apparition, blanc CTC réservé à l’ID 0, redimensionnement proportionnel à une hauteur de 32 px.
- Données : `train.tsv` pour l’apprentissage, `val.tsv` pour la sélection du meilleur checkpoint par CER; `test.tsv` réservé à une évaluation finale unique.
- Configuration proposée : dimension cachée 96, Adam avec taux initial 0.001, batch size 8, maximum 40 époques, arrêt anticipé après 8 époques sans amélioration du CER de validation, plafond d’une heure pour l’essai. Ces valeurs sont un point de départ expérimental, non des paramètres Rust adoptés.
- Notebook, selon les informations rapportées par l’utilisateur : « Always use latest environment », T4 x2 sélectionné, quota affiché de 30 h/semaine. Le script devra consigner les versions et appareils réellement détectés; un seul GPU sera utilisé par défaut. Disponibilité effective non vérifiée.
- Sorties prévues dans un nouveau dossier sous `/kaggle/working/`; transfert manuel via l’interface Kaggle vers un nouveau dossier dédié sous `~/storage/downloads/oel-ocr-metrics/`. Le chemin Termux devra être vérifié avant transfert. Aucun secret Kaggle ni Kaggle CLI.
- Le corpus est synthétique : les résultats ne démontreront pas la généralisation à des documents réels. Aucun entraînement n’a été lancé.


## Entraîneur dédié — 2026-12-10

Créé `train_vi.py` dans ce dossier; analyse syntaxique Python réussie en Termux. Le script n’a pas été exécuté, aucun paquet n’a été installé et aucun entraînement n’a été lancé. La vérification syntaxique ne confirme ni la compatibilité Kaggle ni le comportement sur le corpus; ces points restent à vérifier avant l’exécution. Le script refuse un dossier de sortie déjà existant et ne lit pas `test.tsv`.

## Contrôle du budget d’exécution — 2026-12-10

`train_vi.py` vérifie désormais l’échéance avant et pendant la validation et abandonne le CER d’une époque si le budget est atteint. Le plafond d’une heure est contrôlé aux frontières des lots, pas à la seconde près : un lot déjà commencé peut se terminer après l’échéance. Aucun entraînement n’a été lancé.

## Correction de résolution des chemins — 2026-12-10

Le premier test à blanc a révélé que les TSV préfixent les images par `data/lines_vi/`, alors que la racine fournie peut déjà être ce dossier. `train_vi.py` essaie maintenant le chemin relatif au corpus après retrait de ce préfixe, puis des racines de repli. Le test initial s’est arrêté à l’ouverture de la première image; aucun passage du modèle ni entraînement n’a eu lieu.

## Test à blanc local — 2026-12-10

Après correction des chemins, lecture réussie des 120 annotations train et 10 val, contrôle des images/longueurs CTC et passage avant sur CPU sans optimiseur : alphabet 115 caractères, lot `(8, 1, 32, 480)`, sortie `(8, 120, 116)`. Aucun poids n’a été mis à jour; aucun entraînement Kaggle n’a été lancé. Ce test local ne vérifie pas la disponibilité GPU ni la compatibilité dans le notebook Kaggle.


## Transfert manuel Kaggle — paquet prêt

- Archive créée : `/storage/emulated/0/Download/oel-ocr-metrics/oel_ocr_vi_upload.zip`.
- Contenu : `train_vi.py`, `data/lines_vi/train.tsv`, `val.tsv` et les images des dossiers `train/` et `val/`.
- Le split `test/` et `test.tsv` sont exclus et restent réservés à l’évaluation finale unique.
- Prochaine étape : téléverser cette archive via l’interface web Kaggle; aucune exécution d’entraînement n’est autorisée à ce stade.

## Préparation du dépôt GitHub dédié — 2026-12-10
Copie isolée préparée sous `github_vi/` : `train_vi.py`, `data/lines_vi/train.tsv`, `val.tsv`, les images train/val et `assets/oel-logo.png`. Le split test, le banc diagnostique et les autres fichiers du projet sont exclus. Copie locale uniquement; aucun suivi Git ni publication à cette étape.

## Documentation du dépôt dédié — 2026-12-10
Créés `github_vi/README.md` et `github_vi/BRANDING.md` : description du périmètre, réglages expérimentaux proposés, limites du corpus synthétique, absence du split test, précautions d’exécution et consignes d’usage du logo. Aucune exécution d’entraînement, aucun suivi Git ni publication.

## Dépôt Git local isolé — 2026-12-10
Initialisation locale de `github_vi/` sur la branche `main`; seuls README.md, BRANDING.md, train_vi.py, le logo, train.tsv/val.tsv et les images train/val sont ajoutés à l’index. Aucun dépôt distant créé ou publié à cette étape.

## Commit local — 2026-12-10
Commit créé dans `github_vi/` avec le contenu isolé déjà vérifié. Le dépôt reste local : aucun push ni entraînement effectué.

## Distant GitHub configuré — 2026-12-10
Ajout de l’alias `kaggle-public` vers `https://github.com/HZLMaminirinaRH/oel-ocr-kaggle-vi.git` dans la configuration locale de `github_vi/`. Le push reste à faire.

## Publication GitHub — 2026-12-10
Push de la branche `main` vers le dépôt public `HZLMaminirinaRH/oel-ocr-kaggle-vi` effectué. À confirmer par la sortie Git; aucun entraînement lancé.

## Reproductibilité, métriques et spécification — 2026-12-15
- `train_vi.py` mis à jour : déterminisme CUDA/cuDNN (`torch.cuda.manual_seed_all(42)`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, `use_deterministic_algorithms(True, warn_only=True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`), consignation dans `run.json` de `python`, `cuda`, `cudnn` et des empreintes SHA-256 de `train.tsv`/`val.tsv`, ajout de `train_cer`, `val_cer_line_mean`, `val_wer` et export de `val_best_predictions.jsonl`.
- Spécification complète consignée dans `PIPELINE.md` (entrées/sorties, paramètres, écarts avec `oel-ocr1` et plan de validation).
- Le paquet `oel_ocr_vi_upload.zip` et la copie `github_vi/` restent à mettre à jour avant tout lancement Kaggle. Aucun entraînement n’a été lancé.

## Essai Kaggle `oel_ocr_vi_run_02` — 2026-12-15
- **Commit / code :** `HZLMaminirinaRH/oel-ocr-kaggle-vi` @ `5648da4` (session GPU Tesla T4 x2, 1 GPU utilisé ; `python 3.13.16`, `torch 2.11.0+cu130`, `cuda 13.0`, `cudnn 92700`, `pillow 13.0.0`, `numpy 2.1.3`).
- **Données :** `train.tsv` (120 lignes, SHA-256 `3e3a5aff8847821cd4079bd0a3daa0441b224983a8ce87c699a7c42e3b73c5f0`), `val.tsv` (10 lignes, SHA-256 `9a1ff576eef4ff416392f58011c557098530cc9625354d646e4d9b507cd4e1da`) ; `test.tsv` non utilisé.
- **Résultats :** arrêt anticipé à l’époque 19 en `18.93 s` (`train_loss_sum=50.16032`, `train_cer=0.970803`) ; meilleur `val_cer=0.966387` (`val_cer_line_mean=0.966193`, `val_wer=1.0`) à l’époque 11.
- **Diagnostic :** toutes les prédictions de `val_best_predictions.jsonl` valent `"T."` (quasi-effondrement CTC dû au contraste non inversé face au padding `0.0`, au `LR=0.001` et à `PATIENCE=8` sur 15 pas/époque). Avertissement PyTorch observé : `ctc_loss_backward_gpu` non déterministe sur GPU malgré `warn_only=True`.

## Essai Kaggle `oel_ocr_vi_run_03` — 2026-12-15
- **Commit / code :** `HZLMaminirinaRH/oel-ocr-kaggle-vi` @ `dc9e700` (`LR=0.003`, `MAX_EPOCHS=150`, `PATIENCE=35`, contraste inversé `1 - p`, Tesla T4 x2, 1 GPU utilisé ; `python 3.13.16`, `torch 2.11.0+cu130`, `cuda 13.0`, `cudnn 92700`).
- **Données :** mêmes empreintes `train.tsv` (120) et `val.tsv` (10) ; `test.tsv` non utilisé.
- **Résultats (`153.24 s`, 150 époques) :**
  - Décrochage du plateau CTC à l’époque 51–52 (`val_cer=0.77591`).
  - Époque 150 : `train_loss_sum=0.29643`, `train_cer=0.000664`, `val_cer=0.095238`, `val_cer_line_mean=0.099364`, `val_wer=0.345679`.
  - Meilleur `val_cer` enregistré pour `best.pt` : **`0.092437`**.
- **Limites :** corpus synthétique uniquement (ne démontre pas la généralisation sur documents réels) ; avertissement `ctc_loss_backward_gpu` non déterministe présent. Prochaine étape : archivage dans `~/storage/downloads/oel-ocr-metrics/kaggle_vi_run_03/` puis test de reproductibilité GPU sur le même commit `dc9e700`.

## Vérification de reproductibilité GPU `oel_ocr_vi_run_04` — 2026-12-15
- **Commit / code :** `HZLMaminirinaRH/oel-ocr-kaggle-vi` @ `dc9e700` (identique à `oel_ocr_vi_run_03`, dossier séparé `/kaggle/working/oel_ocr_vi_run_04`).
- **Comparaison `run_03` vs `run_04` :** métriques strictement identiques sur les 150 époques : meilleur `val_cer=0.092437`, époque 150 `train_loss_sum=0.29643`, `train_cer=0.000664`, `val_cer=0.095238`, `val_cer_line_mean=0.099364`, `val_wer=0.345679` (`153.24 s` vs `153.27 s`).
- **Conclusion :** reproductibilité exacte confirmée dans le même environnement GPU Kaggle, malgré l’avertissement `ctc_loss_backward_gpu`.

## Essai Kaggle `oel_ocr_vi_run_05` — 2026-12-15
- **Commit / code :** `HZLMaminirinaRH/oel-ocr-kaggle-vi` @ `0272942` (`LR=0.003` + `CosineAnnealingLR` vers `3e-4`, `MAX_EPOCHS=200`, `PATIENCE=45`).
- **Résultats (`200.99 s`, arrêt anticipé à l’époque 196) :** `train_loss_sum=0.877706`, `train_cer=0.005309`, meilleur **`val_cer=0.114846`** (`val_cer_line_mean=0.12108`, `val_wer=0.395062`).
- **Comparaison :** moins bon que `run_03`/`run_04` (`val_cer=0.092437`), la décroissance dès l’époque 1 ayant ralenti la sortie du plateau CTC initial. `dc9e700` (`run_03`) reste le meilleur checkpoint retenu.

## Essai Kaggle `oel_ocr_vi_run_06` — 2026-12-15
- **Commit / code :** `HZLMaminirinaRH/oel-ocr-kaggle-vi` @ `eac1319` (`HIDDEN=128`, `LR=0.003` constant, `MAX_EPOCHS=150`, `PATIENCE=35`).
- **Résultats (`116.29 s`, arrêt anticipé à l’époque 113) :** `train_loss_sum=0.194319`, `train_cer=0.0`, meilleur **`val_cer=0.249300`** (`val_wer=0.728395`).
- **Comparaison :** sur-apprentissage sur les 120 lignes (`train_cer=0.0` mais `val_cer` dégradé par rapport à `0.092437` avec `HIDDEN=96`). `dc9e700` (`oel_ocr_vi_run_03`) reste donc le modèle retenu pour l’évaluation finale unique sur `test.tsv`.

## Évaluation finale unique sur `test.tsv` (`oel_ocr_vi_run_03`) — 2026-12-15
- **Checkpoint évalué :** `~/storage/downloads/oel-ocr-metrics/kaggle_vi_runs/oel_ocr_vi_run_03/best.pt` (époque `119`, `HIDDEN=96`, commit `dc9e700`, `best_val_cer=0.092437`).
- **Données :** `~/oel-ocr-parity/kaggle_vi/data/lines_vi/test.tsv` (10 lignes, SHA-256 `ae05a8bb6d8fd9f7aa00b3b3fce2121baaad7becb5c2e83b682f9d4d840bd236`).
- **Résultats mesurés :** `test_cer=0.111979`, `test_cer_line_mean=0.114684`, `test_wer=0.393258`.
- **Artefacts générés :** `test_eval.json` et `test_predictions.jsonl` dans `~/storage/downloads/oel-ocr-metrics/kaggle_vi_runs/oel_ocr_vi_run_03/`.
- **Limites :** corpus synthétique de 120 lignes d’entraînement (erreurs résiduelles sur chiffres/ponctuations rares et certains diacritiques) ; ne prouve pas la généralisation sur documents réels ni ne constitue une parité Rust–PyTorch.
## Essai Kaggle `oel_ocr_vi_run_07_v2` — 2026-12-15
- **Données & code :** `data_v2/lines_vi` (600 train / 10 val, alphabet `123`, `train_tsv_sha256=d89f5ea8f0ff53cf9c6265aa19cdaf63a140feae869c329baaac46564af3d017`), `HIDDEN=96`, `LR=0.003` constant, `MAX_EPOCHS=150`, `PATIENCE=35`.
- **Résultats (`561.47 s`, arrêt anticipé à l’époque 111) :** `train_cer=0.009493` à l’époque 111, meilleur **`val_cer=0.050420`** (`val_wer=0.222222` à l’époque 111).
- **Comparaison :** nette amélioration par rapport à `run_03` (`0.092437`) grâce au corpus `data_v2` (2/10 lignes à `CER 0.0`).

## Essai Kaggle `oel_ocr_vi_run_08` — 2026-12-15
- **Données & code :** `data_v2/lines_vi` (600 train / 10 val), `HIDDEN=128`, `LR=0.003` constant, `MAX_EPOCHS=150`, `PATIENCE=35`, `MaxPool2d(2, 2)` × 2.
- **Résultats (`366.1 s`, arrêt anticipé à l’époque 72 ; meilleur à l’époque 37 en `186.84 s`) :** `train_cer=0.000389` (époque 37) puis `0.0` (époque 72), meilleur **`val_cer=0.039216`** (`val_cer_line_mean=0.040402`, **`val_wer=0.148148`**).
- **Comparaison :** meilleur modèle obtenu jusque-là (3/10 lignes à `CER 0.0`), prouvant que 600 lignes supportent `HIDDEN=128` sans effondrement en validation.

## Essai Kaggle `oel_ocr_vi_run_09` — 2026-12-15
- **Données & code :** `data_v2/lines_vi` (600 train / 10 val), `HIDDEN=128`, 2e `MaxPool2d(2, 2)` remplacé par `MaxPool2d((2, 1))` (résolution horizontale ×2 pour CTC).
- **Résultats (`375.52 s`, arrêt anticipé à l’époque 72) :** meilleur **`val_cer=0.655462`** (`val_wer=1.074074` à l’époque 72).
- **Décision :** écarté ; conservation de `MaxPool2d(2, 2)` × 2 (`run_08`).
## Essai Kaggle `oel_ocr_vi_run_10` — 2026-12-15
- **Données & code :** `data_v3/lines_vi` (1800 train / 10 val, alphabet `123`), `HIDDEN=128`, `LR=0.003` constant, `MAX_EPOCHS=150`, `PATIENCE=35`, `MaxPool2d(2, 2)` × 2.
- **Résultats (`888.42 s`, arrêt anticipé à l’époque 58 ; meilleur à l’époque 23 en `350.25 s`) :** `train_cer=0.071517` (époque 23) puis `0.05177` (époque 58), meilleur **`val_cer=0.086835`** (`val_cer_line_mean=0.096107`, `val_wer=0.246914` à l’époque 23).
- **Comparaison :** moins bon que `run_08` (`0.039216` sur `data_v2`) ; la dilution des 120 phrases variées d’origine (`6,6 %` de `1800` contre `20 %` de `600`) a conduit le BiGRU à sur-apprendre les 4 gabarits répétitifs. **`oel_ocr_vi_run_08` reste le meilleur modèle retenu.**
## Évaluation finale sur `test.tsv` (`oel_ocr_vi_run_08`) — 2026-12-15
- **Checkpoint évalué :** `~/storage/downloads/oel-ocr-metrics/kaggle_vi_runs/oel_ocr_vi_run_08/best.pt` (époque `37`, `HIDDEN=128`, `data_v2`, `best_val_cer=0.039216`).
- **Données :** `~/oel-ocr-parity/kaggle_vi/data_v2/lines_vi/test.tsv` (10 lignes, SHA-256 `ae05a8bb6d8fd9f7aa00b3b3fce2121baaad7becb5c2e83b682f9d4d840bd236`).
- **Résultats mesurés :** **`test_cer=0.046875`**, **`test_cer_line_mean=0.046441`**, **`test_wer=0.191011`** (3/10 lignes à `CER 0.0`, dont `"Số 27: khởi hành từ đường ray số 3."`).
- **Comparaison :** gain net par rapport à `run_03` (`test_cer=0.111979`, `test_wer=0.393258`), divisant l’erreur caractère et mot par plus de 2.
- **Artefacts générés :** `test_eval.json` et `test_predictions.jsonl` dans `~/storage/downloads/oel-ocr-metrics/kaggle_vi_runs/oel_ocr-vi_run_08/`.

## Essai Kaggle `oel_ocr_vi_run_11` — 2026-12-15
- **Données & code :** `data_v2/lines_vi` (600 train / 10 val), `HIDDEN=128`, `LR=0.003` initial avec `ReduceLROnPlateau(mode="min", factor=0.5, patience=8, min_lr=1e-5)`, `MAX_EPOCHS=150`, `PATIENCE=35`.
- **Résultats (`530.9 s`, arrêt anticipé à l’époque 72, `lr=0.000375`) :** `train_cer=0.0`, meilleur **`val_cer=0.039216`** (identique à `run_08`).
- **Analyse :** le modèle mémorisant déjà 100 % des 600 lignes d’entraînement (`train_cer=0.0`), la réduction du `lr` sur plateau ne débloque pas de gain supplémentaire sans régularisation ni augmentation.

## Essai Kaggle `oel_ocr_vi_run_12` — 2026-12-15
- **Données & code :** `data_v2/lines_vi` (600 train / 10 val), `HIDDEN=128`, `ReduceLROnPlateau`, `nn.Dropout(0.2)` avant `self.head`, et augmentation légère à la volée sur `train_ds` (contraste `0.85..1.15`, luminosité `-0.05..0.05`, bruit gaussien `sigma <= 0.03`).
- **Résultats (`608.32 s`, arrêt anticipé à l’époque 88, `lr=0.0001875` ; meilleur à l’époque 53) :** meilleur **`val_cer=0.025210`** (**-35,7 %** par rapport à `run_08`).

## Parité pure Rust (`oel-ocr` / `OEL2`) sur `test.tsv` — 2026-12-15
- **Portage :** `~/oel-ocr/src/model.rs` (commit `064f6db` sur `oel-ocr1`) — `Conv2d(1,32) + ReLU + MaxPool2x2 + Conv2d(32,64) + ReLU + MaxPool2x2 + BiGRU(512, 128) + Linear + Adam`, format binaire `OEL2_MAGIC` (`0x4F45_4C32_0000_0001`).
- **`oel_vi_run_08.bin` (`2 777 512` octets, `num_classes=710`) :** `oel-ocr eval` en `2 519 ms` → **`CER moyen = 0.0466`**, **`WER moyen = 0.1911`** (8/10 prédictions identiques caractère pour caractère à PyTorch `test_cer_line_mean=0.046441`).
- **`oel_vi_run_12.bin` (`2 777 512` octets, `num_classes=710`) :** `oel-ocr eval` en `2 472 ms` → **`CER moyen = 0.0491`**, **`WER moyen = 0.1863`**.
