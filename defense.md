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

6. **Jeu arrêté.** Si la vitesse médiane des joueurs est sous 1,05 m/s autour du gain, tout le monde marche : faute, coup franc, remplacement. Le changement est un `arret`.
7. **Équipe installée.** Si l'équipe garde ensuite le ballon plus de 3 s à plusieurs joueurs, le changement est sûr, même si l'instant exact n'a pas été vu.
8. **Gardien.** Trois cas : il a le ballon, le vol du ballon disparaît sur lui (arrêt), ou le ballon perd sa vitesse vers le but à son contact (parade). Un défenseur frôlé juste avant son gardien ne compte pas. Un ballon dégagé derrière sa propre ligne de but donne un corner : ce n'est pas une récupération.

### Pourquoi demander des preuves

La première version trouvait 7 actions sur 7 sur les extraits de réglage, et s'est effondrée sur des extraits neufs : quand le vrai ballon est caché, le suivi sautait sur les chaussures d'un voisin, et chaque saut ressemblait à un changement de possession. Deux réponses : le programme ne conclut qu'avec une preuve, et un vérificateur (`ball_verif.py`) note maintenant chaque candidat pour écarter chaussures, mains et marques peintes.

### Corrections apportées aux passes au passage

- vraie ligne de but blanche (`but.py`), au lieu du bord de la pelouse ;
- un ballon qui franchit une ligne en vol et disparaît est sorti (but compris) ;
- un aller-retour A -> B -> A sans ballon suivi, entre joueurs éloignés, est effacé.

## 3. Résultats

**La méthode n'est pas encore fiable sur des images neuves.** Dernier test : trois extraits d'une minute tirés au hasard, programme figé, actions relevées à l'image avant de lire la sortie, une seule exécution.

| Extrait neuf | Actions réelles | Justes | Partielles | Manquées | En trop |
|---|---|---|---|---|---|
| 104:18 | 0 | 0 | 0 | 0 | 2 |
| 16:26 | 5 | 2 | 0 | 3 | 1 |
| 83:06 | 3 | 0 | 1 | 2 | 0 |
| **Total** | **8** | **2** | **1** | **5** | **3** |

« Partielle » : le changement est trouvé, mais avec le mauvais joueur ou le mauvais type. Test précédent, avec l'ancien suivi du ballon : 10 réelles, 2 justes, 5 partielles, 3 manquées, 10 en trop sur 9 minutes. Le rythme des fausses actions est le même (environ une par minute), donc aucun progrès n'est démontré sur des images neuves, et plus de la moitié des vraies actions sont manquées. Avec si peu d'actions, l'écart entre les deux tests est à prendre avec prudence.

Le test a montré deux défauts, corrigés depuis : gardien pris pour un joueur (sa couleur est maintenant mesurée une fois pour le match, `calib_gardiens.py`) et règles 7 et « adversaire au contact ». **La version corrigée n'a pas été testée sur un extrait neuf.** Sur les 23 extraits avec référence, tous utilisés pour le réglage : 25 actions réelles, 14 justes, 6 partielles, 5 manquées, 3 en trop. Ce score ne prédit pas le résultat ailleurs.

**Test suivant, comparé à la liste officielle** (`eval_opta.py`, équipe et instant à 3 s près, pas le joueur). On compte les changements d'équipe en plein jeu :

| Extraits | Réels | Trouvés | En trop |
|---|---|---|---|
| 23 extraits, presque tous de réglage | 36 | 23 | 4 |
| **79:14 et 90:41, neufs, version figée avant** | 3 | 2 | 1 |

Trois actions seulement sur les extraits neufs : trop peu pour conclure. Celle en trop suit un but non reconnu.

| Erreur restante | Cause |
|---|---|
| 16:26, trois actions manquées | touches très brèves en 2 s ; joueur sombre non détecté dans les fumigènes |
| 83:06, interception du 4 donnée au 5 deux secondes plus tard | ballon perdu de vue pendant 2,5 s |
| première minute, interception du 8 | ballon non vu pendant 16 s avant l'action |
| 4:20, 64:18, 89:25, 99:27, 83:06 | changement trouvé, mais tacleur ou type faux dans un groupe serré |

## 4. Limites

- Une touche de moins de 0,2 s dans un groupe reste souvent attribuée au voisin.
- Un joueur non détecté (fumigènes, joueur caché) ne peut recevoir aucune action.
- Peu d'actions : 25 en tout. Les pourcentages auraient peu de sens.
- Les références ont été relevées par une seule lecture ; plusieurs ont dû être corrigées ensuite, il reste donc probablement des erreurs. Celles du dernier test ont été lues sur des images centrées sur le ballon suivi.
- Les fautes et hors-jeu ne sont pas reconnus en tant que tels.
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
