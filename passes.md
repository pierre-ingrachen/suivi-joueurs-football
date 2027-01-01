# Détection des passes : démarche, méthode et résultats

Ce document explique comment les passes sont détectées à partir de la vidéo, pourquoi la méthode a cette forme, ce qui a été essayé puis abandonné, et ce que valent les résultats. Le détail chronologique est dans `JOURNAL.md`.

## 1. L'essentiel

- **Objectif** : pour chaque passe, donner l'instant, le passeur, le receveur et le résultat (réussie ou ratée), en vue des statistiques du match.
- **Idée centrale** : on ne cherche pas « quel joueur est le plus proche de la balle », mais **où la trajectoire de la balle se casse**. Une balle en vol suit une courbe régulière ; une touche se voit à la cassure de cette courbe. Une passe est un vol entre deux touches de joueurs différents.
- **Résultats** : 10/10 sur l'extrait qui a servi à corriger la méthode, 22 passes justes sur 25 annoncées sur un extrait jamais vu.
- **Aucune passe, position ni couleur n'est écrite en dur.** Les listes vérifiées à l'œil servent seulement à calculer le score.

## 2. Vocabulaire

| Terme | Sens |
|---|---|
| image traitée | une image sur deux de la vidéo (0,08 s entre deux images) |
| hauteur de joueur | unité de distance : la taille à l'image d'un joueur proche de la balle, environ 1,8 m |
| repère compensé | positions corrigées du mouvement de la caméra, pour qu'un point fixe du terrain reste fixe |
| balle « détectée » / « interpolée » | vue par le modèle / estimée entre deux images où elle est vue (cercle rouge / orange) |
| touche | contact d'un joueur avec la balle |
| vol | trajet de la balle entre deux touches |
| piste | suite de boîtes que le suivi attribue à une même personne |

**Pourquoi la hauteur de joueur ?** Un même mouvement fait moins de pixels au fond du terrain qu'au premier plan, et moins encore quand la caméra dézoome. Diviser par la taille d'un joueur au même endroit rend les seuils valables partout.

## 3. La chaîne complète

```
vidéo
  -> track_raw.py     détection (YOLO11l réentraîné) et suivi (BoT-SORT) des personnes
  -> postprocess.py   lignes du terrain, équipes par couleur, arbitres, gardiens, 22 emplacements
  -> suivi22.py       numéros fixes 1 à 22
  -> ball_detect.py   candidats « balle » à chaque image, puis recadrage agrandi là où elle manque
  -> ball_verif.py    note de chaque candidat : ballon, ou chaussure, main, marque peinte
  -> track_ball.py    choix de la vraie trajectoire de la balle parmi les candidats
  -> passes.py        vols, touches, passes
```

Une passe ne peut être juste que si les trois maillons le sont : **la balle, l'identité des joueurs, puis la règle de décision**. Une bonne partie du travail a donc porté sur les deux premiers.

Commande unique : `sh run_extrait.sh DEBUT_EN_SECONDES DUREE NOM` (environ 10 minutes pour 60 s de vidéo).

## 4. La démarche, étape par étape

### 4.1 Première version : des seuils de proximité

Règle de départ : un joueur a la balle si elle est à moins de 0,3 hauteur de sa boîte ; une passe est un changement de joueur. Sur la première minute, cela donnait 18 passes, dont beaucoup de fausses. Des règles ont été ajoutées une à une (deux images de contact, coéquipier préféré dans une mêlée, traversées brèves ignorées), jusqu'à un bon résultat sur cette minute.

### 4.2 L'échec qui a tout changé

Même programme sur un extrait tiré au hasard (35:54) : **2 passes justes et 8 fausses**. Les règles avaient été ajustées à une seule minute. Trois causes distinctes :

1. **La balle suivie n'était pas la balle.** Sur 39 instants pointés à la main, elle n'était au bon endroit que 17 fois : le suivi s'accrochait à des chaussures blanches.
2. **Un joueur passait pour un arbitre.** Le numéro 20 était devant un panneau publicitaire, dont la couleur se mélangeait à celle du maillot.
3. **Le principe des seuils était fragile.** Une balle qui survole un joueur ressemble à un contact, et un contact bref ressemble à du bruit.

Conséquence sur la méthode de travail : une liste vérifiée à l'œil par extrait, un score automatique (`eval_passes.py`), et chaque modification rejouée sur tous les extraits.

### 4.3 Réparer la balle

| Problème | Solution |
|---|---|
| Chaussures blanches prises pour la balle | Pour chaque joueur, on mesure la part d'images où une « balle » apparaît à ses pieds : 20 à 50 % avec des chaussures blanches, 1 à 7 % pour les autres. Plus elle est forte, moins on croit une balle vue à cet endroit. Un ballon réellement conduit par un autre joueur reste crédible. |
| Longue relance refusée car « trop rapide » | Les vitesses sont corrigées du zoom, qui varie de 0,47 à 1,6. |
| Point de penalty pris pour la balle | Une marque peinte est immobile et aplatie par la perspective (largeur/hauteur d'environ 2,4) ; un ballon arrêté reste rond (1,0 à 1,25). |
| Vrai ballon effacé à côté d'une ligne | Une tache de plus de 0,3 joueur est un bout de ligne et n'écarte plus rien. |
| Ballon posé au corner écarté comme point fixe | Gardé s'il est vu presque en continu pendant 5 s au même endroit, à 6 px près. |

La trajectoire est ensuite choisie par **programmation dynamique** : parmi toutes les suites possibles de candidats, on prend celle qui cumule le plus de confiance pour le moins de déplacements improbables.

Résultat : **17/39 -> 39/39** à 35:54. Sur 10:54, 38/40 -> 37/40, soit un point de moins.

### 4.4 Remplacer les seuils par un découpage de la trajectoire

- **Essai abandonné** : estimer le possesseur image par image (algorithme de Viterbi). Au mieux 4/10 et 3/6, quel que soit le réglage : cette approche lisse le temps et efface les touches brèves, comme les remises en une touche.
- **Méthode retenue** : découper toute la trajectoire en vols et en touches (section 5). Elle donne 7/10 et 5/6 dès le premier essai, sans réglage fin.

### 4.5 N'accepter que ce qui est prouvé

Les fausses passes restantes venaient de sauts du suivi, d'une chaussure à celle du voisin. D'où la règle la plus utile : **la balle doit avoir été vue libre, loin des pieds de tout le monde, pendant le trajet**. Un saut de chaussure à chaussure ne passe jamais par l'herbe vide entre les deux. Avec la gestion des duels, des sorties et des allers-retours éclair : 10/10 et 6/6.

### 4.6 Tester ailleurs : les identités

Un premier test sur un extrait jamais vu (86:00) a montré de bonnes passes en jeu ouvert, mais des gardiens sans numéro et l'un d'eux compté dans la mauvaise équipe.

- **Gardiens** : leurs couleurs étaient apprises sur des personnes hors du terrain. Il faut maintenant être vu sur la pelouse, et la tolérance de couleur se mesure sur des pistes entières (écart des joueurs à leur équipe : 24 au plus ; gardiens : 28 au moins).
- **Un piège** : la caméra suspendue au-dessus du terrain a été prise pour un gardien, car à l'image elle semble posée sur la pelouse.
- **Attribution des numéros** : le suivi coupe souvent un joueur en plusieurs pistes. L'ancien remplissage, piste après piste, laissait un joueur sans numéro pendant 19 s alors qu'une autre répartition le plaçait. Il est remplacé par un calcul optimal : dix chemins dans le temps par équipe, qui couvrent le plus d'images pour le moins d'enchaînements improbables (flot de coût minimal).
- **Réglage mesuré** : des pistes connues ont été coupées au hasard, pour compter combien d'enchaînements étaient retrouvés. Prédire la position du joueur par sa vitesse et ignorer les pistes de moins d'une seconde fait passer de 88,6 % à 93,0 %.
- **Numéros stables** : un extrait retraité garde ses numéros (`numeros.csv`), donc les remarques faites sur une vidéo restent valables.

### 4.7 Derniers cas

- **Corner à la fin de 35:54** : le tireur est caché par le juge de touche. Plutôt que d'attribuer la passe au joueur qui a posé le ballon, elle est écartée (« tireur_inconnu »).
- **Passe 4->6 à 54 s de 86:00** : elle ne parcourt que 0,8 hauteur de joueur et était écartée comme trop courte. Abaisser simplement le seuil créait une fausse passe à 40:30. La règle retenue accepte une passe très courte si le receveur garde ensuite la balle au moins 0,5 s.

## 5. La méthode de `passes.py`

### Étape 1 : découper la trajectoire

On cherche l'explication la moins coûteuse de toute la trajectoire. Chaque élément a un coût :

| Élément | Coût |
|---|---|
| **Vol** | écart entre la balle et une courbe lisse (degré 2 jusqu'à 1 s, degré 3 au-delà), pour un bruit normal de 0,08 hauteur de joueur |
| **Touche** | 4, plus la distance balle-joueur ; +3 si la balle n'est pas vue à cet instant |
| **Changement d'équipe** | +2,5 |
| **Conduite de balle** | faible, tant que la balle reste près du même joueur |
| **Cassure sans joueur** (rebond, erreur de suivi) | 7 |

- **Balle qui survole un joueur** : la courbe ne se casse pas. Un seul vol explique tout, et ajouter une touche coûterait 4 pour rien.
- **Vraie touche** : la courbe se casse. Une seule courbe s'en écarterait beaucoup, donc payer une touche revient moins cher.

La distance est mesurée aux pieds de préférence ; le haut du corps coûte un peu plus, pour les têtes. Si un joueur perd sa boîte quelques images, sa position est interpolée. Le minimum exact est trouvé par programmation dynamique, sans tester toutes les combinaisons.

### Étape 2 : nettoyer les possessions

- Une possession de moins d'une seconde, sans balle vue libre ni avant ni après, est retirée.
- Un aller-retour A -> B -> A entre joueurs éloignés est effacé si la balle n'est suivie (vue libre, sans saut) dans aucun des deux sens : c'est la balle suivie qui a sauté sur B. Un arrêt de jeu entre les deux empêche ce nettoyage.

### Étape 3 : repérer les arrêts de jeu

Un ballon en l'air paraît souvent dehors, à cause de la perspective. L'arrêt n'est retenu que si la balle est vue au moins trois fois hors du terrain **et** qu'elle y ralentit, y reste 2,5 s ou disparaît ensuite plus d'une seconde. La ligne de but blanche elle-même est cherchée à l'image (`but.py`), et non le bord de la pelouse, situé plus loin. Un ballon qui franchit une ligne en vol puis disparaît est sorti, but compris. Le jeu reprend quand la balle est revue dans le terrain, libre et en mouvement.

### Étape 4 : classer chaque échange

| Résultat | Condition |
|---|---|
| `reussie` | le receveur est un coéquipier |
| `ratee` | un adversaire touche la balle, ou le coéquipier la perd aussitôt sous la pression d'un adversaire |
| `non_prouvee` | balle vue libre sur moins de 2 images |
| `courte` / `duel` | trajet inférieur à 1,2 hauteur entre coéquipiers (0,7 si la balle est gardée 0,5 s) / à 1,5 entre adversaires |
| `incertaine` | balle trop longtemps perdue de vue |
| `hors_terrain`, `sortie` | joueur hors des limites / ballon sorti juste après un contact adverse |
| `tireur_inconnu` | ballon posé, tireur non vu |

Seules `reussie` et `ratee` comptent. Les autres sont affichées avec `--detail`, ce qui permet de savoir **pourquoi** une passe manque. Quand un adversaire gagne un duel, le destinataire noté est le coéquipier qui disputait le ballon.

## 6. Résultats

| Extrait | Rôle | Résultat |
|---|---|---|
| 35:54 | réglage | 10/10, aucune fausse (au départ : 2 justes, 8 fausses) |
| Première minute | réglage | 6/6 ; la passe 2->8 à 36,7 s, longtemps en suspens, est une fausse passe et n'est plus annoncée |
| 86:00 | test, puis corrections (gardiens, passe courte) | 14/14 |
| **40:30** | **test sur un extrait jamais vu, tiré au hasard** | **22 passes justes sur 25 annoncées** |

**Version actuelle (nouveau suivi du ballon)**, mesurée sur des extraits de réglage seulement. Le tableau ci-dessus date de la version précédente.

| Extrait | Justes | Fausses |
|---|---|---|
| 35:54 | 9/10 | 1 |
| Première minute | 4/6 | 0 |
| 86:00 (référence corrigée : 12 passes) | 12/12 | 1 |
| 10:54 | 14/18 | 0 (3 avant) |

La première minute recule : une passe est perdue car la reprise après une touche est estimée trop tard, l'autre n'est pas trouvée. À 40:30, les trois erreurs connues ont disparu, mais les passes modifiées n'ont pas été revues à l'image. 

**Comparaison avec la liste officielle des actions** (`eval_opta.py`, équipe et instant à 2 s près, pas le joueur) :

| Extraits | Passes officielles | Trouvées | Bonne issue | En trop |
|---|---|---|---|---|
| 23 extraits, presque tous de réglage | 229 | 188 | 179 | 38 |
| **79:14 et 90:41, neufs, version figée avant** | 14 | 10 | 9 | 2 |

Environ la moitié des passes en trop tombent pendant un arrêt de jeu. Quand presque tous les joueurs marchent, seule la dernière frappe (la remise en jeu) compte (`--pause`) ; un but n'est pas encore toujours reconnu (90:41, 22 s).

**Comment lire ces chiffres :**

- 35:54 et la première minute ont servi à construire la méthode : leur score est forcément flatteur.
- Pour 86:00, la liste de référence est la sortie du programme, vérifiée sur la vidéo et complétée par la passe manquante. Ce n'est pas un comptage fait à l'aveugle.
- **40:30 est la meilleure estimation disponible**, mais elle ne mesure que la justesse des passes annoncées ; les passes manquées n'y ont pas été comptées. L'extrait est aussi une longue possession, donc plutôt facile.
- Les quatre extraits font une minute chacun et viennent du même match.

**Sensibilité** (un réglage modifié à la fois, mesurée pendant la mise au point) : 35:54 restait à 9 ou 10 sur 10 ; la première minute était plus fragile, de 4 à 6 sur 6.

## 7. Limites connues

- **Voisin de la balle** : les trois erreurs de 40:30 sont de vraies passes attribuées à un joueur tout proche de la balle (3,8 s : 17->10 au lieu de 4->10 ; 35,2 s : 10->6 au lieu de 5->6 ; 52,2 s : 6->8 au lieu de 6->5). Piste : quand un échange est « non prouvé », fusionner les deux possessions et garder le joueur le plus crédible.
- **Mêlées devant le but** : fausses passes et échanges de numéros entre coéquipiers.
- **Tirs** : un tir arrêté par le gardien compte comme une passe ratée.
- **Touches jouées à la main** : pas encore traitées à part.
- **Distances** : en hauteurs de joueur, pas en mètres. Il faudrait passer aux coordonnées du terrain (homographie).
- **Un seul match testé.** Les couleurs sont mesurées au coup d'envoi et rien n'est propre à ce match dans les règles, mais un autre match n'a pas été essayé.

## 8. Ce qu'il faut retenir pour l'expliquer

1. **Corriger la cause, pas le symptôme.** Beaucoup de fausses passes venaient de la balle ou des identités, pas de la règle de passe.
2. **Une cassure de trajectoire dit plus qu'une distance.** C'est le changement d'idée qui a débloqué le problème.
3. **Exiger une preuve.** Mieux vaut écarter un cas douteux, en disant pourquoi, que l'inventer.
4. **Se méfier d'un bon score sur l'extrait de réglage.** C'est l'échec sur un extrait tiré au hasard qui a mené à la bonne méthode.
5. **Mesurer chaque changement partout.** Plusieurs corrections qui semblaient bonnes en cassaient une autre ailleurs ; les références l'ont montré tout de suite.

## 9. Refaire et vérifier

```sh
sh run_extrait.sh 2430 60 mon_extrait          # traite 60 s à partir de 40:30
python passes.py out_mon_extrait --detail      # possessions et échanges écartés
```

Pour retrouver un score de référence, il faut les mêmes numéros de joueurs que dans la liste. On les fournit avant le traitement :

```sh
mkdir -p out_essai_35m54 && cp reference/numeros_essai_35m54.csv out_essai_35m54/numeros.csv
sh run_extrait.sh 2154 60 essai_35m54
python eval_passes.py out_essai_35m54 reference/passes_essai_35m54.csv
```

Même chose avec `debut_60s` (début à 0 s) et `test_86m00` (début à 5160 s).

**Reproductibilité.** Le programme, les poids du modèle, les couleurs du match et les références sont dans le dépôt ; la vidéo ne l'est pas. Sur une autre machine ou une autre version des bibliothèques, les détections peuvent varier légèrement, donc quelques passes aussi. Cela n'a été vérifié que sur un seul ordinateur.

Sorties dans `out_NOM/` : `passes.csv` (une ligne par passe), `passes_joueurs.csv` (totaux par joueur), `passes_tracking.mp4` (vidéo annotée).

## Reprise du jeu et tireur (2027-01-01)

Après une sortie, la reprise était datée au moment où le ballon était déjà libre, ce qui effaçait la passe de remise en jeu. Elle est maintenant datée à la
frappe, en remontant la course du ballon. Un ballon posé une seconde puis joué doucement compte aussi comme une reprise (six mètres court), et le joueur
au ballon à cet instant est le tireur. Sur 25 extraits de réglage : 194 passes officielles trouvées sur 243 (193 avant), 40 en trop (38 avant), dont une qui
figure dans notre référence de la première minute.

Les passes manquées sont surtout des remises en jeu (12 sur 18 avant cette correction) et des têtes (7 sur 13), contre 26 sur 183 en jeu courant. Une touche à
la main n'est pas comptée, puisqu'elle part de derrière la ligne ; la liste officielle, elle, la compte.

`ecartees.csv` garde les échanges non comptés et leur motif. La page de relecture (`relecture.py`) les propose comme moments à vérifier.

## Passes sûres et passes à confirmer

`accord.py` refait l'analyse avec douze réglages voisins et note combien de fois chaque passe revient. Sur 34 extraits déjà utilisés pour les réglages, une passe
revue par au moins 11 variantes sur 12 est juste 84 fois sur 100 ; les autres, 27 fois sur 100. Une passe ratée de moins de 6 hauteurs de joueur est le plus souvent
un ballon perdu au duel (10 cas sur 14).

`periode.py` ne compte donc ni les unes ni les autres : la page de relecture les propose, avec les passes que seules des variantes trouvent. Effet sur ces extraits :
21 passes en trop au lieu de 53, 216 passes officielles comptées au lieu de 234 sur 304. Effet sur une période neuve : non mesuré.
