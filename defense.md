# Changements de possession et actions défensives : méthode et résultats

Script : `defense.py`, lancé après `passes.py`. Il n'utilise aucun nouveau calcul YOLO.

## 1. Ce qui est compté

| Type | Définition |
|---|---|
| `tacle` | un joueur prend le ballon à un adversaire qui l'avait, au contact, et son équipe le récupère (lui ou un coéquipier) |
| `interception` | tout autre gain dans le jeu : passe coupée, passe ratée, ballon qui traîne, remise en touche perdue |
| `gardien` | le gardien prend ou arrête le ballon de l'adversaire |

Deux autres lignes figurent dans `defense.csv` sans compter comme actions : `arret` (le ballon change d'équipe parce qu'il est sorti) et `incertain` (l'équipe semble changer, mais la preuve est insuffisante). Un ballon dévié que l'adversaire garde n'est pas noté.

## 2. La méthode

`passes.py` découpe la trajectoire du ballon en vols et en touches, et donne la liste des possessions : qui, de quand à quand (`possessions.csv`), plus les sorties de balle (`arrets.csv`). `defense.py` raisonne ensuite par équipe.

1. **Séquences.** Les touches successives d'une même équipe forment une séquence. Il faut 0,8 s de contrôle réel (ballon aux pieds, ou passe où il est vu libre) ; en dessous, c'est une déviation et l'autre équipe n'a pas perdu le ballon.
2. **Arrêts de jeu.** Un ballon sorti coupe la séquence : pas d'action défensive. À la reprise, l'équipe qui remet en touche est celle du joueur qui a le ballon dans la demi-seconde de la reprise ; à défaut, elle est lue à la couleur du maillot du lanceur. Un ballon gardé dans les mains d'un joueur de champ signale aussi un jeu arrêté (faute, coup franc) : un changement d'équipe dans les 10 s qui suivent est un `arret`.
3. **Gain.** Deux séquences successives d'équipes différentes, sans arrêt entre elles.
4. **Type.** Gardien ; sinon tacle si le perdant avait le ballon depuis 0,3 s et que les deux joueurs étaient au contact ; sinon interception. Si le ballon arraché file vers un coéquipier, le tacle va au joueur qui était au contact du perdant et plus près que lui du ballon. Si le perdant est masqué à ce moment-là, sa position est interpolée (trous de moins de 3 s).
5. **Preuve.** Un gain devient `incertain` si :
   - le ballon est vu moins de 30 % du temps sur 3 s (caméra ailleurs, ballon posé) pendant une seconde ou plus, entre la perte et 2 s après le gain ;
   - dans les 2 s suivantes, il reste plus souvent près d'un adversaire que nettement au gagnant ;
   - il passe devant le gardien sans changer de direction (moins de 45°) ;
   - il est vu au moins deux fois à plus de 2 hauteurs du gagnant pendant que celui-ci est censé l'avoir ;
   - il « revient » à une équipe dont la perte était elle-même incertaine.

   Une séquence surtout aveugle est ignorée, sauf si elle passe par le gardien, qui cache le ballon dans ses bras. Un ballon « tenu » plus de 2 s au-dessus de la taille par un joueur de champ est aussi ignoré : c'est une main prise pour le ballon, ou une remise en touche.

Les distances sont en hauteurs de joueur (~1,8 m). Aucun joueur, instant, position ou couleur n'est écrit en dur.

### Pourquoi l'étape 5

La première version trouvait 7 actions sur 7 sur les extraits de réglage, et s'est effondrée sur des extraits neufs : 0 juste sur 1 et 3 en trop à 99:27, 5 en trop à 2:31. Quand le vrai ballon est caché ou hors champ, le suivi saute sur les chaussures d'un voisin, et chaque saut ressemble à un changement de possession. Modifier le suivi du ballon a été essayé (9 réglages) : chaque gain ici coûtait des passes justes ailleurs. Le programme garde donc ces positions, mais ne conclut que s'il a une preuve. Le prix à payer : une vraie action mal vue peut finir en `incertain`.

### Corrections apportées aux passes au passage

- vraie ligne de but blanche (`but.py`), au lieu du bord de la pelouse ;
- un ballon qui franchit une ligne en vol et disparaît est sorti (but compris) ;
- un aller-retour A -> B -> A sans ballon suivi, entre joueurs éloignés, est effacé.

## 3. Résultats

**La méthode n'est pas encore fiable sur des images neuves.** Neuf extraits d'une minute ont été tirés au hasard ; les actions ont été relevées à l'image avant de lire la sortie du programme.

| Extrait neuf | Actions réelles | Justes | Partielles | Manquées | En trop |
|---|---|---|---|---|---|
| 92:56 | 3 | 1 | 2 | 0 | 0 |
| 67:25 | 0 | 0 | 0 | 0 | 0 |
| 4:20 | 2 | 1 | 1 | 0 | 2 |
| 89:25 | 1 | 0 | 1 | 0 | 1 |
| 64:18 | 1 | 0 | 1 | 0 | 2 |
| 31:13 | 1 | 0 | 0 | 1 | 1 |
| 73:35 | 1 | 0 | 0 | 1 | 1 |
| 32:53 | 0 | 0 | 0 | 0 | 2 |
| 102:05 | 1 | 0 | 0 | 1 | 1 |
| **Total** | **10** | **2** | **5** | **3** | **10** |

« Partielle » : le changement est trouvé, mais avec le mauvais joueur ou le mauvais type. Des règles ont été ajoutées entre ces extraits : seul 102:05 mesure la version finale. Quatre extraits plus anciens, lus avec une première version, donnaient 1 action trouvée sur 2 et 10 en trop.

Version finale sur les 20 extraits avec référence : 19 actions réelles, 11 justes, 3 partielles, 5 manquées, 2 en trop. Ce score ne prédit pas le résultat sur un autre extrait, car 19 de ces 20 extraits ont servi au réglage.

| Erreur restante | Cause |
|---|---|
| 99:27, tacle du 10 manqué ; 31:13, interception du 5 manquée | le suivi du ballon saute sur une chaussure ou une main |
| 73:35, gardien 21 manqué | fausse balle au bord du terrain |
| 89:25, tacle donné au 16 au lieu du 19 ; 64:18, interception donnée au 6 au lieu du 8 | mauvais voisin du ballon |
| 10:54, interception du 3 manquée et donnée au 4 ; 92:56, interception donnée au 15 au lieu du 14 | touche très brève mal attribuée : un joueur frôlé par le ballon est pris pour celui qui le touche, ou l'inverse |
| 102:05, interception du 5 manquée | sur le dégagement, le suivi reste sur la chaussure d'un joueur |
| 102:05, interception du 1 en trop | remplacements : ballon hors champ, suivi accroché aux chaussures |

## 4. Limites

- Le verrou est le suivi du ballon. Le remède le plus prometteur (non essayé) est un détecteur de ballon entraîné sur des images annotées avec chaussures, mains et marques peintes comme contre-exemples.
- Peu d'actions : 19 en tout. Les pourcentages auraient peu de sens.
- Les références ont été relevées par une seule lecture ; deux extraits revus par une deuxième personne (92:56 et 10:54) ont donné chacun une correction, il en reste donc probablement d'autres.
- Les fautes, hors-jeu et remplacements ne sont pas reconnus ; un arrêt de jeu n'est vu que si le ballon sort ou est tenu dans les mains.
- Les `incertain` ne sont pas comptés : les totaux par joueur sont incomplets.
- Un seul match testé.

## 5. Utilisation

```sh
python defense.py out_NOM --video          # après passes.py --video ; --detail affiche séquences et motifs
python eval_defense.py out_NOM reference/defense_NOM.csv
```

| Fichier | Contenu |
|---|---|
| `defense.csv` | une ligne par changement : seconde, type, joueur, équipe, qui a perdu le ballon |
| `defense_joueurs.csv` | tacles, interceptions, actions de gardien par joueur |
| `possession_equipes.csv` | périodes de possession de chaque équipe |
| `defense_tracking.mp4` | vidéo de contrôle : équipe en possession, compteurs, action en cours |

Les numéros de joueurs sont propres à chaque extrait.
