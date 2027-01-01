# Tirs et buts

`cage.py DOSSIER` puis `tirs.py DOSSIER` (après `passes.py`), sans nouveau calcul YOLO. Sorties : `tirs.csv` (instant, tireur, équipe,
résultat, preuve) et `buts.json` (instant du but, instant de la reprise). `passes.py` et `defense.py` relisent ces fichiers.

## Méthode

1. **La cage** (`cage.py`) : deux poteaux et une barre blanche posés sur la ligne de but, suivis d'image en image. 50 images contrôlées
   sur 25 extraits : 50 justes.
2. **Le tir** : ballon qui part vite des pieds d'un attaquant vers la cage (ou juste à côté), vu sur au moins 3 images de sa ligne
   droite. La recherche porte sur tous les candidats du ballon, car le suivi perd souvent un tir. Sont écartés : jeu arrêté, corner,
   ballon reçu par un coéquipier, ballon joué par un défenseur ou venu de plus loin, ballon vu nettement ailleurs.
3. **Le but** : reconnu par la célébration, pas par le ballon, rarement visible dans le filet. De 4 à 9 s après le tir, au moins 2
   attaquants sont au bord du terrain et les attaquants courent au moins 1,5 fois plus vite que les défenseurs.
4. **Les autres résultats** : `arrete` (ballon au gardien), `contre` (vol coupé par un défenseur), `a_cote`.
5. **La reprise** : après un but, rien ne compte jusqu'à l'engagement, reconnu quand chaque équipe est de son côté de la ligne
   médiane pendant 1,5 s.
6. **La confirmation, sur une période longue** (`periode.py`) : un but supposé n'efface rien à lui seul. Il est retenu si l'engagement est vu
   35 à 200 s après, refusé si le jeu continue (au moins 2 passes entre 3 et 40 s) sans engagement, sinon la page pose la question.

## Résultats (comparés à la liste officielle, 25 extraits qui ont tous servi au réglage)

| | Résultat |
|---|---|
| Buts | 3 sur 3, aucun faux |
| Tirs | 11 sur 13, 2 en trop (deux centres) |
| Bon résultat du tir | 8 sur 11 (les contres sont mal reconnus) |
| Engagements | 2 sur 2, aucun faux |
| Passes en trop | 40 -> 36, sans perdre de passe juste |

## Limites

- Les seuils de la célébration viennent de 3 buts seulement. Premier essai neuf (19:00-24:00) : le but trouvé, plus un faux à 21:46, écarté
  depuis par la confirmation ; cette correction n'a pas encore été essayée sur un extrait neuf.
- Un but sans célébration serait manqué ; un but refusé mais fêté serait compté.
- Un seul extrait contient à la fois un but et l'engagement qui suit (19:00-24:00).
- Tireur sans boîte : but « inconnu » (104:18). L'instant peut être celui de la passe décisive (1 à 2 s d'écart).
- Tirs manqués : 73:35 (contré, ballon masqué) et 99:27 (ballon vu sur 3 images).
