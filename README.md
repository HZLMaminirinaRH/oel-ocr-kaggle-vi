# OCR vietnamien — expérience Kaggle

![Logo oel-ocr](assets/oel-logo.png)

Dépôt isolé pour préparer une expérience OCR vietnamien sous PyTorch. Le corpus fourni est synthétique : ses résultats ne démontrent pas une généralisation à des documents réels.

## Contenu

- `train_vi.py` : entraîneur BiGRU + CTC dédié à cette expérience.
- `data/lines_vi/train.tsv` et `data/lines_vi/train/` : données d’apprentissage.
- `data/lines_vi/val.tsv` et `data/lines_vi/val/` : données de validation pour le suivi du CER.
- `assets/oel-logo.png` : logo du projet.

Le split test est volontairement absent. Le dépôt ne contient pas le banc diagnostique Rust–PyTorch ni le prototype Rust.

## Paramètres proposés

Hauteur d’image 32 px, hidden size 96, Adam avec learning rate 0,001, batch size 8, maximum 40 époques, patience 8 et plafond d’exécution d’une heure. L’alphabet est construit à partir du train; l’ID 0 est le blanc CTC. Ces valeurs sont des réglages proposés pour l’expérience, pas des paramètres Rust adoptés ni une preuve de parité.

## Exécution Kaggle

Utiliser une session Kaggle avec GPU disponible et les données sous `data/lines_vi/`. Les sorties prévues doivent rester dans un nouveau dossier de `/kaggle/working/`. Vérifier les chemins et l’appareil réellement accessible avant toute exécution normale : `train_vi.py` commence l’entraînement. Le plafond horaire est contrôlé entre les lots; un lot commencé peut légèrement dépasser cette limite.

Aucun entraînement n’a été lancé. Ne pas utiliser `test.tsv` pour l’apprentissage ou le choix de modèle; il est réservé à une évaluation finale unique, quand un protocole et une mesure seront décidés.

## Résultats et limites

Rapporter les mesures effectivement observées, les paramètres réellement utilisés et les éventuelles erreurs. Une amélioration ne doit pas être annoncée sans comparaison mesurée. Un résultat sur ce corpus synthétique ne garantit pas la performance sur des scans ou documents réels.

## Marque

Voir [BRANDING.md](BRANDING.md) pour les consignes relatives au logo et à l’identité visuelle.
