"""Compare les sorties d'un ou plusieurs extraits à la liste officielle des actions du match (vérification seulement, jamais lue par les calculs).
Usage : eval_opta.py [--detail] NOM=DEBUT_SECONDES=DOSSIER ...
Liste attendue : data/opta/evenements.json (temps de jeu à la seconde). Le décalage entre la vidéo et l'horloge du match est
mesuré par mi-temps, sur tous les extraits à la fois : c'est celui qui aligne le plus de passes."""
import csv, json, sys
from pathlib import Path
detail = "--detail" in sys.argv
ex = [a.split("=") for a in sys.argv[1:] if "=" in a]
D = json.load(open(Path(__file__).parent / "data/opta/evenements.json"))
NAME, TEAM = D["playerIdNameDictionary"], {D["home"]["teamId"]: "equipe_1", D["away"]["teamId"]: "equipe_2"}   # ce match : sombres = domicile
TOL = 2.0
DEBUT, FIN = 1.0, 3.0   # passe frappée au bord de l'extrait (réception ou frappe non visible) : comptée si trouvée, pas comme manquée
EV = [dict(t=e["minute"] * 60 + (e.get("second") or 0), half=e["period"]["value"], team=TEAM[e["teamId"]], who=NAME.get(str(e.get("playerId")), "-"),
           type=e["type"]["displayName"], ok=e["outcomeType"]["displayName"] == "Successful") for e in D["events"] if e["period"]["value"] in (1, 2)]
# changements d'équipe en plein jeu, selon les définitions du projet : l'équipe qui jouait le ballon le perd, l'autre le récupère vraiment
# (une passe, une récupération, une interception, un tacle ou une prise du gardien). Un ballon seulement dévié (contre, tête, dégagement
# manqué) et repris par l'équipe d'avant ne compte pas ; une remise en jeu (touche, coup franc, six mètres, corner, engagement) non plus.
QUAL = {id(q): {k["type"]["displayName"] for k in e["qualifiers"]} for q, e in zip(EV, [e for e in D["events"] if e["period"]["value"] in (1, 2)])}
RESTART = {"ThrowIn", "FreekickTaken", "GoalKick", "CornerTaken", "KickOff", "IndirectFreekickTaken"}
HAS = {"Pass", "BallRecovery", "Interception", "Tackle", "Claim", "KeeperPickup", "TakeOn", "MissedShots", "SavedShot", "Goal", "Dispossessed", "Save"}
DEAD = {"Foul", "OffsideGiven", "OffsidePass", "OffsideProvoked", "CornerAwarded", "Goal", "Start", "End"}
CHANGE, owner, dead = [], None, True
for e in EV:
    if e["type"] in DEAD:
        dead = True
        continue
    if e["type"] not in HAS or (e["type"] == "Tackle" and not e["ok"]) or (e["type"] == "Save" and "KeeperSaveInTheBox" not in QUAL[id(e)] and "KeeperSaveObox" not in QUAL[id(e)] and "StandingSave" not in QUAL[id(e)] and "DivingSave" not in QUAL[id(e)]):
        continue
    if not dead and not RESTART & QUAL[id(e)] and owner and owner["team"] != e["team"] and owner["half"] == e["half"]:
        CHANGE.append(e)
    owner, dead = e, False
rows = lambda f: list(csv.DictReader(open(f))) if Path(f).exists() else []


def match(A, B, off, tol=TOL):
    """Appariement dans l'ordre du temps, même équipe, qui apparie le plus d'actions (puis le moins d'écart)."""
    n, m = len(A), len(B)
    S = [[(0, 0.0, None)] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            best = max((S[i + 1][j][0], S[i + 1][j][1], "i"), (S[i][j + 1][0], S[i][j + 1][1], "j"))
            d = abs(A[i]["t"] - off - B[j]["t"])
            if A[i]["team"] == B[j]["team"] and d <= tol:
                best = max(best, (S[i + 1][j + 1][0] + 1, S[i + 1][j + 1][1] - d, "ij"))
            S[i][j] = best
    i = j = 0; P = []
    while i < n and j < m:
        k = S[i][j][2]
        if k == "ij": P.append((i, j))
        i += k != "j"; j += k != "i"
    return P


X = []
for name, start, folder in ex:
    s = float(start)
    dur = float(rows(f"{folder}/ball.csv")[-1]["frame"]) / 25
    p = [dict(t=s + float(r["depart_s"]), team=r["equipe_de"], ok=r["resultat"] == "reussie", txt=f'{r["de"]}->{r["a"]}') for r in rows(f"{folder}/passes.csv")]
    d = [dict(t=s + float(r["seconde"]), team=r["equipe"], type=r["type"], txt=r["joueur"]) for r in rows(f"{folder}/defense.csv") if r["type"] in ("tacle", "interception", "gardien")]
    X.append(dict(name=name, dir=folder, s=s, dur=dur, p=p, d=d))
P_ = {h: [e for e in EV if e["half"] == h and e["type"] == "Pass"] for h in (1, 2)}
OFF = {}
for h in (1, 2):
    xs = [x for x in X if (x["s"] < 3000) == (h == 1)]
    if xs:
        score = {}
        for o in range(-10, 60) if h == 1 else range(300, 1500):
            near = lambda q: any(q["team"] == e["team"] and abs(q["t"] - o - e["t"]) <= 1 for e in P_[h])
            score[o] = sum(near(q) for x in xs for q in x["p"])
        OFF[h] = max(score, key=score.get)
        if "--decalage" in sys.argv:   # peu d'extraits : le calage peut se tromper ; « 10,1142 » mesuré sur 23 extraits de ce match
            OFF[h] = int(sys.argv[sys.argv.index("--decalage") + 1].split(",")[h - 1])
        print(f"mi-temps {h} : décalage vidéo - horloge {OFF[h]} s ({score[OFF[h]]} passes alignées sur {sum(len(x['p']) for x in xs)}, 2e meilleur hors voisinage {max(v for k, v in score.items() if abs(k - OFF[h]) > 4)})")
tot = dict.fromkeys(("vraies", "trouvees", "issue", "annoncees", "def", "deft", "defa", "chg", "chgt"), 0)
print(f"{'extrait':16} passes : officielles trouvées(bonne issue) annoncées | actions défensives : officielles trouvées annoncées")
for x in X:
    h = 1 if x["s"] < 3000 else 2
    a, b = x["s"] - OFF[h], x["s"] - OFF[h] + x["dur"]
    ref = [e for e in P_[h] if a <= e["t"] <= b]
    pr = match(x["p"], ref, OFF[h])
    got = {q[1] for q in pr}
    cut = [j for j, e in enumerate(ref) if j in got or a + DEBUT <= e["t"] <= b - FIN]
    pr = [(i, cut.index(j)) for i, j in pr]
    ref = [ref[j] for j in cut]
    good = sum(x["p"][i]["ok"] == ref[j]["ok"] for i, j in pr)
    # le changement d'équipe : tacle réussi, interception, récupération, arrêt ; une seule action par équipe en 3 s
    dr = []
    for e in EV:
        if e["half"] == h and a <= e["t"] <= b and (e["type"] in ("Interception", "BallRecovery", "Save", "Claim", "KeeperPickup") or (e["type"] == "Tackle" and e["ok"])):
            if not any(q["team"] == e["team"] and e["t"] - q["t"] <= 3 for q in dr):
                dr.append(e)
    dp = match(x["d"], dr, OFF[h], 3.0)
    dc = [e for e in CHANGE if e["half"] == h and a <= e["t"] <= b]
    dq = match(x["d"], dc, OFF[h], 3.0)
    dc = [e for j, e in enumerate(dc) if j in {q[1] for q in dq} or a + DEBUT <= e["t"] <= b - FIN]
    for k, v in zip(tot, (len(ref), len(pr), good, len(x["p"]), len(dr), len(dp), len(x["d"]), len(dc), len(dq))): tot[k] += v
    x["n"] = (len(ref), len(pr), good, len(x["p"]))
    print(f"{x['name']:16} {len(ref):4} {len(pr):4} ({good:2}) {len(x['p']):4} | {len(dr):3} {len(dp):3} {len(x['d']):3} | changements {len(dc):3} {len(dq):3}")
    if detail:
        L = [(e["t"] + OFF[h] - x["s"], "MANQUE " + e["who"] + (" reussie" if e["ok"] else " ratee")) for j, e in enumerate(ref) if j not in {q[1] for q in pr}]
        L += [(q["t"] - x["s"], "EN TROP " + q["txt"]) for i, q in enumerate(x["p"]) if i not in {q_[0] for q_ in pr}]
        L += [(x["p"][i]["t"] - x["s"], f"ok {x['p'][i]['txt']} = {ref[j]['who']}" + ("" if x["p"][i]["ok"] == ref[j]["ok"] else " MAUVAISE ISSUE")) for i, j in pr]
        L += [(e["t"] + OFF[h] - x["s"], f"   DEF officielle {e['type']} {e['who']}" + ("" if j in {q[1] for q in dp} else " MANQUEE")) for j, e in enumerate(dr)]
        L += [(q["t"] - x["s"], f"   DEF annoncée {q['type']} {q['txt']}" + ("" if i in {q_[0] for q_ in dp} else " EN TROP")) for i, q in enumerate(x["d"])]
        ok_ = {id(e) for e in dc}; hit = [q[1] for q in dq]; full = [e for e in CHANGE if e["half"] == h and a <= e["t"] <= b]
        L += [(e["t"] + OFF[h] - x["s"], f"      CHG {e['type']} {e['who']}" + ("" if j in hit else " MANQUE")) for j, e in enumerate(full) if id(e) in ok_]
        L += [(q["t"] - x["s"], f"      CHG annoncé {q['type']} {q['txt']} EN TROP") for i, q in enumerate(x["d"]) if i not in {q_[0] for q_ in dq}]
        for t, s_ in sorted(L): print(f"   {t:5.1f} {s_}")
# tirs et buts : même équipe, à 2 s près
SHOT = {"Goal": "but", "SavedShot": "arrete", "MissedShots": "a_cote", "ShotOnPost": "a_cote"}
nt = nf = ng = ni = na = 0
for x in X:
    h = 1 if x["s"] < 3000 else 2
    if not (Path(x["dir"]) / "tirs.csv").exists():
        continue
    mine = [dict(t=x["s"] + float(r["t"]), team=r["equipe"], res=r["resultat"], who=r["joueur"]) for r in rows(f"{x['dir']}/tirs.csv")]
    ref = [dict(e, res="contre" if e["type"] == "SavedShot" and "Blocked" in QUAL[id(e)] else SHOT[e["type"]]) for e in EV
           if e["half"] == h and e["type"] in SHOT and x["s"] - OFF[h] <= e["t"] <= x["s"] - OFF[h] + x["dur"]]
    pr = match(mine, ref, OFF[h])
    nt += len(ref); nf += len(pr); na += len(mine); ni += sum(mine[i]["res"] == ref[j]["res"] for i, j in pr)
    if mine or ref:
        print(f"tirs {x['name']:16}", " ; ".join([f"{mine[i]['t'] - x['s']:.1f} {mine[i]['res']} (officiel {ref[j]['res']}, {ref[j]['who']})" for i, j in pr]
              + [f"MANQUE {e['t'] + OFF[h] - x['s']:.0f} {e['res']}" for j, e in enumerate(ref) if j not in {q[1] for q in pr}]
              + [f"EN TROP {e['t'] - x['s']:.1f} {e['res']}" for i, e in enumerate(mine) if i not in {q[0] for q in pr}]))
if nt or na:
    print(f"TOTAL tirs : {nf}/{nt} trouvés, {ni} avec le bon résultat, {na - nf} en trop")
if "--court" in sys.argv: print("COURT", " ".join(f"{x['name']}:{x['n'][0]},{x['n'][1]},{x['n'][2]},{x['n'][3]}" for x in X))
print(f"TOTAL passes : {tot['trouvees']}/{tot['vraies']} trouvées, {tot['issue']} avec la bonne issue, {tot['annoncees'] - tot['trouvees']} en trop sur {tot['annoncees']} annoncées")
print(f"TOTAL actions défensives : {tot['deft']}/{tot['def']} trouvées, {tot['defa'] - tot['deft']} en trop sur {tot['defa']} annoncées")
print(f"TOTAL changements d'équipe en jeu : {tot['chgt']}/{tot['chg']} trouvés, {tot['defa'] - tot['chgt']} en trop sur {tot['defa']} annoncés")
