# Suivi des joueurs de football : PSG - Inter, finale de la Ligue des champions

Détection et suivi des joueurs et de la balle sur la « Tactical Cam » du match (1920x1080, 25 fps), avec pour objectif une feuille de statistiques par joueur sur le match entier.

## État du projet

| Brique | État |
|---|---|
| Détection des joueurs, arbitres, gardiens, balle | fonctionne (YOLO11l fine-tuné) |
| Suivi et numéros 1 à 22 | fonctionne sur des extraits de 30 à 90 s ; des échanges de numéros subsistent |
| Couleurs des équipes | mesurées au coup d'envoi ; testé sur ce seul match |
| Suivi de la balle | position en partie interpolée ; un vérificateur écarte chaussures, mains et marques peintes |
| Passes (passeur, receveur, réussie ou ratée) | fonctionne en jeu ouvert ; une version antérieure donnait 22 justes sur 25 annoncées sur un extrait jamais vu, la version actuelle, sur 2 minutes neuves comparées à la liste officielle, trouve 10 passes sur 14 avec 2 en trop, voir [passes.md](passes.md) |
| Changements de possession, tacles, interceptions, gardien | expérimental, **pas fiable sur un extrait neuf** : dernier test sur 2 minutes neuves comparées à la liste officielle du match : 2 changements d'équipe sur 3 trouvés, 1 en trop ; trop peu d'actions pour conclure, voir [defense.md](defense.md) |
| Tirs et buts | 3 buts sur 3 et 11 tirs sur 13, 2 tirs en trop, 8 résultats de tir justes sur 11 ; mesuré **seulement sur des extraits de réglage**, voir [tirs.md](tirs.md) |
| Feuille de statistiques | fonctionne par période (`feuille.py`), avec des noms donnés en cliquant ; premier essai sur 5 minutes |
| Match entier | **pas encore traité** |

Seules les passes de quatre extraits d'une minute ont une liste vérifiée à l'oeil (`reference/`). Aucune vérité terrain complète n'existe pour les positions : les autres chiffres ci-dessous sont des mesures de cohérence ou des contrôles à l'oeil, pas une précision.

## Installation

```sh
pip install -r requirements.txt   # et ffmpeg
```

La vidéo du match n'est pas fournie. La placer à la racine du dépôt (son nom doit contenir `Tactical`).

`run_extrait.sh` utilise `python3` par défaut ; pour un autre environnement : `PY=chemin/vers/python sh run_extrait.sh ...`. Les scripts de `finetuning/` contiennent un chemin local à adapter.

## Utilisation

```sh
sh run_extrait.sh DEBUT_SECONDES DUREE_SECONDES NOM
```

Résultats dans `out_NOM/` :

| Fichier | Contenu |
|---|---|
| `positions22.csv` | position de chaque numéro à chaque image traitée |
| `absences.csv` | numéros absents et motif (hors champ, perdu) |
| `arbitres.csv` | arbitres, mis de côté |
| `ball.csv` | balle, avec son état (détectée, interpolée, perdue) |
| `passes.csv`, `passes_joueurs.csv` | passes une par une, et totaux par joueur |
| `possessions.csv`, `arrets.csv` | possessions successives et sorties de balle |
| `defense.csv`, `defense_joueurs.csv` | actions défensives une par une, et totaux par joueur |
| `possession_equipes.csv` | périodes de possession de chaque équipe |
| `tracking.mp4`, `ball_tracking.mp4`, `passes_tracking.mp4`, `defense_tracking.mp4` | vidéos de contrôle |
| `numeros.csv` | numéros du premier traitement, repris si l'extrait est retraité (à supprimer pour repartir de zéro) |

Pour corriger un échange de numéros : créer `out_NOM/corrections.csv` (une ligne `seconde,a,b`), puis relancer `suivi22.py`, `track_ball.py`, `passes.py` et `defense.py`.

## Méthodes

1. **Détection et suivi** (`track_raw.py`) : YOLO11l, images en 1920 px ; `completer.py` récupère les joueurs vus par YOLO mais écartés par le suivi ; BoT-SORT avec ré-identification et compensation du mouvement de caméra (`botsort_foot.yaml`).
2. **Couleurs du match** (`calib_match.py`, `colors.py`) : couleur médiane du torse, pelouse retirée, mesurée au coup d'envoi. Aucune couleur d'équipe n'est écrite en dur dans ce mode. `calib_gardiens.py` ajoute celle des gardiens à partir d'extraits déjà traités.
3. **Règles métier** (`postprocess.py`) :
   - lignes de touche et de but détectées à chaque image ; la position des pieds décide si une personne est sur le terrain ;
   - pistes coupées quand la couleur du maillot change ou après une absence de plus d'une seconde ;
   - effectif fixe de 22 (10 joueurs de champ et 1 gardien par équipe) ;
   - mouvement de caméra cumulé par flot optique, pour comparer les positions.
4. **Numéros 1 à 22** (`suivi22.py`) : un joueur absent garde son numéro.
5. **Balle** (`ball_detect.py`, `track_ball.py`) : candidats à très bas seuil, seconde passe sur un recadrage agrandi, trajectoire choisie par programmation dynamique ; les points fixes (point de penalty) sont écartés. `ball_verif.py` note chaque candidat sur 5 images (poids `finetuning/ballon_verif.pt`, entraînement `finetuning/train_verif.py`), et `track_ball.py --verif` utilise cette note. `--shoes` pénalise les chaussures prises pour la balle. `--keeper` (balle dans les mains du gardien) est désactivé : il a produit une fausse prise sur un joueur de champ.
6. **Passes** (`passes.py`, `touche.py`, `marques.py`) : trajectoire de la balle découpée en vols et en touches ; une passe n'est retenue que si la balle a été vue libre entre les deux joueurs. Démarche et limites dans [passes.md](passes.md), score avec `eval_passes.py`. `accord.py` repère les passes fragiles, proposées à la relecture au lieu d’être comptées.
7. **Actions défensives** (`defense.py`, `but.py`) : possessions regroupées par équipe, puis chaque changement classé en tacle, interception, gardien, arrêt de jeu ou « incertain » (non compté) quand le ballon n'est pas assez vu. Démarche et limites dans [defense.md](defense.md), score avec `eval_defense.py`.
8. **Tirs et buts** (`cage.py`, `tirs.py`, `cote.py`) : ballon frappé vers la cage ; le but est reconnu par la célébration, puis rien ne compte jusqu'à l'engagement. Démarche et limites dans [tirs.md](tirs.md).

`postprocess.py` produit aussi les positions dans un repère compensé de la caméra, mais **pas encore en mètres** (pas d'homographie).

## Modèles

| Fichier | Description |
|---|---|
| `yolo11l.pt` | poids COCO d'origine ([Ultralytics](https://github.com/ultralytics/ultralytics), licence AGPL-3.0) |
| `finetuning/yolo11l_foot.pt` | fine-tuné sur 1000 images (ancien, conservé) |
| `finetuning/yolo11l_foot_v2.pt` | fine-tuné sur le dataset complet ; **utilisé par `run_extrait.sh`** |

Classes des modèles fine-tunés : joueur, gardien, arbitre, balle. Données : [va-sah7v/football-eitpt](https://universe.roboflow.com/va-sah7v/football-eitpt) (Roboflow). Entraînement : `finetuning/train_colab.ipynb` (Colab, images en 960 px, 30 époques).

Premier modèle, sur sa validation (150 images) : mAP50 0,74 ; joueur : précision 0,81, rappel 0,86 ; rappel du gardien 0,70, de l'arbitre 0,75, de la balle 0,50.

Comparaison sur trois extraits, nombre d'images où la balle est détectée (non vérifié à l'oeil) :

| Extrait | Premier modèle | v2 |
|---|---|---|
| 750 images | 448 | 523 |
| 750 images | 370 | 443 |
| 375 images | 159 | 205 |

## Autres scripts

| Fichier | Rôle |
|---|---|
| `eval_tracks.py`, `diag_ids.py` | mesures de fragmentation des pistes (prévus pour 1500 images sans sous-échantillonnage) |
| `track_players.py` | première version du suivi (historique) |
| `finetuning/track_ft.py` | suivi sans règles métier, pour comparaison |
| `finetuning/compare.sh`, `finetuning/run_keeper.sh` | essais comparatifs sur des extraits donnés |

## Pistes écartées

- ByteTrack : remplacé par BoT-SORT (pas de compensation du mouvement de caméra).
- Recoller les pistes avec un écart plus long : risque de lier deux joueurs différents.
- Recadrage agrandi autour du gardien pour voir la balle dans ses mains : au mieux 4 images sur 41.
- Identités dans un amas de joueurs (célébration de but) : non fiables.

## Limites et suite

- Échanges entre joueurs proches de même couleur non détectés.
- Changements de joueurs, mi-temps et plans hors jeu non gérés.
- Actions défensives : fautes et hors-jeu non détectés ; erreurs quand la balle suivie saute sur une chaussure ou une main.
- Passes : erreurs dans les mêlées, tirs comptés comme passes ratées.
- À faire : comptage de référence à la main sur d'autres phases de jeu, remise à zéro des identités à chaque coup d'envoi, traitement du match par morceaux.
- Calcul : environ 15 h estimées pour le match entier sur un MacBook Air M5, une image sur deux.

## Une période longue : notebook et feuille de stats

`sh preparer_drive.sh` crée `drive_foot/`, à copier dans « Mon Drive ». Ouvrir `analyse_match_3.ipynb` dans Colab (GPU T4) et suivre les étapes :
calcul minute par minute, page où l'on nomme les joueurs en cliquant dessus, puis une feuille de stats par méthode (`feuille.py`) et sa
comparaison avec la feuille officielle (`comparer.py`). Les noms et maillots sont dans `joueurs.json`, à changer pour un autre match ou après des
remplacements (`joueurs_81m00.json`). La méthode 2 montre un extrait vidéo à chaque doute entre deux joueurs (`doutes.py`).
Une dernière page (`relecture.py`) fait défiler toute la vidéo avec les actions trouvées, pour corriger, supprimer ou ajouter ; `feuille.py` en tire la
feuille finale, à part des feuilles automatiques.
Temps mesuré sur Colab gratuit avant la mise en parallèle : 16,6 minutes de calcul par minute de match. La version actuelle n'y a pas encore été mesurée.
