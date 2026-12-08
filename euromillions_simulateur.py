#!/usr/bin/env python3
"""
Simulateur EuroMillions : tire des boules au hasard jusqu'à retomber
exactement sur la combinaison sortie (5 numéros + 2 étoiles).

Usage :
    python3 euromillions_simulateur.py            # dernier tirage officiel (récupéré en ligne)
    python3 euromillions_simulateur.py --date 2026-12-04   # un tirage officiel précis
    python3 euromillions_simulateur.py 7 12 23 34 45 --etoiles 3 9   # combinaison au choix
    python3 euromillions_simulateur.py --historique        # tous les tirages de l'année
    python3 euromillions_simulateur.py --historique 2025   # ... d'une autre année
    python3 euromillions_simulateur.py --historique --simuler   # les retrouver tous par simulation

L'historique est enregistré dans historique_euromillions_<année>.csv, à côté
du script : il sert aussi de secours quand internet n'est pas disponible.

Si les résultats officiels ne peuvent pas être récupérés (pas d'internet...),
le script demande la combinaison au clavier.

Le script affiche le nombre de tirages qu'il a fallu, le temps écoulé,
et ce que cela représenterait en années de tirages réels (2 par semaine).

Probabilité de gagner le jackpot : 1 sur 139 838 160.
"""

import argparse
import csv
import io
import json
import random
import sys
import time
import urllib.request
from collections import Counter
from datetime import date, datetime
from pathlib import Path

NB_NUMEROS, MAX_NUMERO = 5, 50
NB_ETOILES, MAX_ETOILE = 2, 12
COMBINAISONS = 139_838_160  # C(50,5) * C(12,2)

try:
    import numpy as np
except ImportError:  # le script fonctionne aussi sans numpy, mais plus lentement
    np = None


def fmt(n):
    """Formate un nombre à la française : 1 234 567."""
    return f"{n:,.0f}".replace(",", " ")


def masque(valeurs):
    """Encode un ensemble de numéros en entier (1 bit par numéro)."""
    m = 0
    for v in valeurs:
        m |= 1 << v
    return m


def valider(valeurs, nb, maxi, nom):
    if len(valeurs) != nb or len(set(valeurs)) != nb:
        sys.exit(f"Erreur : il faut {nb} {nom} différents.")
    if any(not 1 <= v <= maxi for v in valeurs):
        sys.exit(f"Erreur : les {nom} doivent être entre 1 et {maxi}.")


def tirage_unique(rng):
    nums = sorted(rng.sample(range(1, MAX_NUMERO + 1), NB_NUMEROS))
    etoiles = sorted(rng.sample(range(1, MAX_ETOILE + 1), NB_ETOILES))
    return nums, etoiles


def simuler_python(cible_n, cible_e, rng, afficher):
    """Version pure Python (≈ 1 million de tirages/s)."""
    pop_n = range(1, MAX_NUMERO + 1)
    pop_e = range(1, MAX_ETOILE + 1)
    essais = 0
    while True:
        essais += 1
        # On teste d'abord les étoiles (1 chance sur 66) : c'est plus rapide.
        if masque(rng.sample(pop_e, NB_ETOILES)) != cible_e:
            if essais % 5_000_000 == 0:
                afficher(essais)
            continue
        if masque(rng.sample(pop_n, NB_NUMEROS)) == cible_n:
            return essais


def tirer_lot(gen, lot):
    """
    Tire un lot de grilles avec numpy et renvoie (masques numéros, masques étoiles).
    On tire chaque boule dans l'urne et on écarte les grilles où une boule
    sortirait deux fois : chaque combinaison reste exactement équiprobable,
    comme un vrai tirage sans remise, mais c'est bien plus rapide à calculer.
    """
    n = np.left_shift(np.int64(1), gen.integers(1, MAX_NUMERO + 1, (lot, NB_NUMEROS), dtype=np.int64))
    e = np.left_shift(np.int64(1), gen.integers(1, MAX_ETOILE + 1, (lot, NB_ETOILES), dtype=np.int64))
    mn, me = n.sum(axis=1), e.sum(axis=1)
    distincts = (np.bitwise_or.reduce(n, axis=1) == mn) & (np.bitwise_or.reduce(e, axis=1) == me)
    return mn[distincts], me[distincts]


def simuler_numpy(cible_n, cible_e, seed, afficher, lot=1_000_000):
    """Version vectorisée avec numpy (beaucoup plus rapide)."""
    gen = np.random.default_rng(seed)
    essais = 0
    prochain_affichage = 5_000_000
    while True:
        mn, me = tirer_lot(gen, lot)
        gagnants = np.flatnonzero((me == cible_e) & (mn == cible_n))
        if gagnants.size:
            return essais + int(gagnants[0]) + 1
        essais += mn.size
        if essais >= prochain_affichage:
            afficher(essais)
            prochain_affichage += 5_000_000


def cle(masque_n, masque_e):
    """Une seule clé entière pour une combinaison complète (numéros + étoiles)."""
    return ((masque_n >> 1) << MAX_ETOILE) | (masque_e >> 1)


def simuler_plusieurs(cibles, seed, afficher, forcer_python=False, lot=1_000_000):
    """
    Tire des grilles en continu et note, pour chaque combinaison cible,
    après combien de tirages elle est sortie pour la première fois.
    Toutes les cibles sont cherchées en même temps dans le même flux de tirages.
    Renvoie {indice de la cible: nombre de tirages} (partiel si Ctrl+C).
    """
    attente = {}
    for i, (n, e) in enumerate(cibles):
        attente.setdefault(cle(masque(n), masque(e)), []).append(i)
    trouves, essais = {}, 0
    prochain_affichage = 50_000_000

    try:
        if np is not None and not forcer_python:
            gen = np.random.default_rng(seed)
            while attente:
                cles = cle(*tirer_lot(gen, lot))
                for pos in np.flatnonzero(np.isin(cles, np.fromiter(attente, dtype=np.int64))):
                    k = int(cles[pos])
                    if k in attente:  # première apparition seulement
                        for i in attente.pop(k):
                            trouves[i] = essais + int(pos) + 1
                essais += cles.size
                if essais >= prochain_affichage:
                    afficher(essais, len(trouves), len(cibles))
                    prochain_affichage += 50_000_000
        else:
            rng = random.Random(seed)
            pop_n, pop_e = range(1, MAX_NUMERO + 1), range(1, MAX_ETOILE + 1)
            while attente:
                essais += 1
                k = cle(masque(rng.sample(pop_n, NB_NUMEROS)), masque(rng.sample(pop_e, NB_ETOILES)))
                if k in attente:
                    for i in attente.pop(k):
                        trouves[i] = essais
                if essais >= prochain_affichage:
                    afficher(essais, len(trouves), len(cibles))
                    prochain_affichage += 50_000_000
    except KeyboardInterrupt:
        print("\nArrêté avant la fin : résultats partiels.")
    return trouves


def simuler_historique(annee, seed, forcer_python=False):
    """Retrouve par simulation chacun des tirages officiels de l'année."""
    print(f"Récupération des tirages {annee}...")
    tirages = tirages_annee(annee)
    if not tirages:
        print(f"Aucun tirage trouvé pour {annee}.")
        return

    print(f"\nSimulation des {len(tirages)} tirages de {annee}, tous en même temps.")
    print(f"Chaque combinaison a 1 chance sur {fmt(COMBINAISONS)} de sortir à chaque tirage.")
    if np is None or forcer_python:
        print("⚠ Sans numpy, ça peut prendre des heures (pip install numpy).")
    print("Tirages en cours... (Ctrl+C pour arrêter et voir les résultats partiels)\n")

    debut = time.time()

    def afficher(n, nb_trouves, total):
        ecoule = time.time() - debut
        print(f"  {fmt(n):>13} tirages  ({fmt(n / ecoule)}/s)  {nb_trouves}/{total} retrouvés", flush=True)

    trouves = simuler_plusieurs([(t["numeros"], t["etoiles"]) for t in tirages], seed, afficher, forcer_python)
    duree = time.time() - debut

    print("\n   N°  Date         Numéros              Étoiles    Tirages simulés")
    print("  " + "─" * 70)
    for i, t in enumerate(tirages):
        nums = " ".join(f"{n:2d}" for n in t["numeros"])
        etoiles = " ".join(f"{e:2d}" for e in t["etoiles"])
        resultat = fmt(trouves[i]) if i in trouves else "pas encore"
        print(f"  {i + 1:3d}  {t['date']:%d/%m/%Y}   {nums}   ★ {etoiles}   {resultat:>15}")
    print("  " + "─" * 70)

    if trouves:
        valeurs = sorted(trouves.values())
        moyenne = sum(valeurs) / len(valeurs)
        rapide = min(trouves, key=trouves.get)
        lent = max(trouves, key=trouves.get)
        print(f"  Retrouvés : {len(trouves)}/{len(tirages)} en {duree:.1f} s")
        print(f"  Le plus rapide : {tirages[rapide]['date']:%d/%m/%Y} après {fmt(trouves[rapide])} tirages")
        print(f"  Le plus long   : {tirages[lent]['date']:%d/%m/%Y} après {fmt(trouves[lent])} tirages")
        print(f"  Moyenne        : {fmt(moyenne)} tirages (théorie : {fmt(COMBINAISONS)})")
        print(f"  En vrai, à 2 tirages par semaine, la moyenne représente ~{fmt(moyenne / 104)} ans de jeu"
              f" et {fmt(moyenne * 2.5)} € de grilles.")


# --------------------------------------------------------------------------
# Récupération des résultats officiels
# --------------------------------------------------------------------------

URL_API = "https://euromillions.api.pedromealha.dev/v1/draws?year={annee}"
URL_CSV_UK = "https://www.national-lottery.co.uk/results/euromillions/draw-history/csv"


def telecharger(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (simulateur-euromillions)"})
    with urllib.request.urlopen(req, timeout=15) as rep:
        return rep.read().decode("utf-8-sig")


def tirages_api(annee):
    """Source 1 : API publique euromillions.api.pedromealha.dev (JSON)."""
    tirages = []
    for t in json.loads(telecharger(URL_API.format(annee=annee))):
        tirages.append({
            "date": date.fromisoformat(str(t["date"])[:10]),
            "numeros": sorted(int(n) for n in t["numbers"]),
            "etoiles": sorted(int(e) for e in t["stars"]),
        })
    return tirages


def tirages_uk():
    """Source 2 : historique CSV de la National Lottery (180 derniers jours)."""
    tirages = []
    for ligne in csv.DictReader(io.StringIO(telecharger(URL_CSV_UK))):
        ligne = {k.strip(): (v or "").strip() for k, v in ligne.items() if k}
        tirages.append({
            "date": datetime.strptime(ligne["DrawDate"], "%d-%b-%Y").date(),
            "numeros": sorted(int(ligne[f"Ball {i}"]) for i in range(1, 6)),
            "etoiles": sorted(int(ligne[f"Lucky Star {i}"]) for i in range(1, 3)),
        })
    return tirages


def fichier_historique(annee):
    return Path(__file__).with_name(f"historique_euromillions_{annee}.csv")


def lire_historique_local(annee):
    """Historique déjà enregistré sur le disque (permet de travailler hors ligne)."""
    fichier = fichier_historique(annee)
    if not fichier.exists():
        return []
    with fichier.open(encoding="utf-8", newline="") as f:
        return [{
            "date": date.fromisoformat(l["date"]),
            "numeros": [int(l[f"n{i}"]) for i in range(1, 6)],
            "etoiles": [int(l[f"e{i}"]) for i in range(1, 3)],
        } for l in csv.DictReader(f)]


def enregistrer_historique(annee, tirages):
    fichier = fichier_historique(annee)
    with fichier.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "n1", "n2", "n3", "n4", "n5", "e1", "e2"])
        for t in tirages:
            w.writerow([t["date"].isoformat(), *t["numeros"], *t["etoiles"]])
    return fichier


def tirages_annee(annee, bavard=True):
    """
    Tous les tirages officiels connus de l'année, du plus ancien au plus récent.
    Fusionne les sources en ligne et le fichier local, puis met à jour ce fichier.
    """
    sources = [
        ("API EuroMillions", lambda: tirages_api(annee)),
        ("National Lottery", tirages_uk),
        ("fichier local", lambda: lire_historique_local(annee)),
    ]
    par_date, en_ligne = {}, False
    for nom, charger in sources:
        try:
            tirages = charger()
        except Exception as err:  # réseau, format inattendu...
            if bavard:
                print(f"  ⚠ {nom} indisponible ({err.__class__.__name__}: {err})")
            continue
        for t in tirages:
            valide = (t["date"].year == annee
                      and len(set(t["numeros"])) == NB_NUMEROS
                      and len(set(t["etoiles"])) == NB_ETOILES)
            if valide and t["date"] not in par_date:  # la 1re source a la priorité
                par_date[t["date"]] = t | {"source": nom}
                en_ligne |= nom != "fichier local"
    tirages = [par_date[d] for d in sorted(par_date)]
    if tirages and en_ligne:
        enregistrer_historique(annee, tirages)
    return tirages


def resultats_officiels(date_voulue=None):
    """Renvoie le tirage officiel demandé (ou le plus récent), ou None."""
    annee = (date_voulue or date.today()).year
    tirages = tirages_annee(annee)
    if not tirages and date_voulue is None:
        # Début d'année : le dernier tirage peut être dans l'année précédente.
        tirages = tirages_annee(annee - 1, bavard=False)
    if date_voulue:
        tirages = [t for t in tirages if t["date"] == date_voulue]
        if not tirages:
            print(f"  ⚠ Aucun tirage trouvé le {date_voulue:%d/%m/%Y}")
    return tirages[-1] if tirages else None


def afficher_historique(annee):
    """Affiche tous les tirages de l'année et quelques statistiques."""
    print(f"Récupération des tirages {annee}...")
    tirages = tirages_annee(annee)
    if not tirages:
        print(f"Aucun tirage trouvé pour {annee}.")
        return

    print(f"\n  EuroMillions {annee} : {len(tirages)} tirages\n")
    print("   N°  Date         Numéros              Étoiles")
    print("  " + "─" * 50)
    for i, t in enumerate(tirages, 1):
        nums = " ".join(f"{n:2d}" for n in t["numeros"])
        etoiles = " ".join(f"{e:2d}" for e in t["etoiles"])
        print(f"  {i:3d}  {t['date']:%d/%m/%Y}   {nums}   ★ {etoiles}")

    freq_n = Counter(n for t in tirages for n in t["numeros"])
    freq_e = Counter(e for t in tirages for e in t["etoiles"])
    jamais = [n for n in range(1, MAX_NUMERO + 1) if n not in freq_n]
    print("  " + "─" * 50)
    print("  Numéros les plus sortis : "
          + ", ".join(f"{n} ({c}x)" for n, c in freq_n.most_common(5)))
    print("  Étoiles les plus sorties : "
          + ", ".join(f"{e} ({c}x)" for e, c in freq_e.most_common(3)))
    if jamais:
        print(f"  Numéros jamais sortis : {', '.join(map(str, jamais))}")

    if all(t["source"] != "API EuroMillions" for t in tirages) and tirages[0]["date"] > date(annee, 1, 15):
        print("  ℹ L'API principale n'a pas répondu : la National Lottery ne couvre que les"
              " 180 derniers jours, le début de l'année peut manquer.")
    print(f"\n  Fichier d'historique : {fichier_historique(annee).name}")


def demander(message, nb, maxi):
    saisie = input(f"{message} ({nb} nombres entre 1 et {maxi}, séparés par des espaces) : ")
    try:
        return [int(x) for x in saisie.replace(",", " ").split()]
    except ValueError:
        sys.exit("Erreur : saisie invalide.")


def main():
    p = argparse.ArgumentParser(description="Simule des tirages EuroMillions jusqu'à retrouver la combinaison sortie.")
    p.add_argument("numeros", nargs="*", type=int, help="les 5 numéros sortis (1-50)")
    p.add_argument("-e", "--etoiles", nargs=2, type=int, help="les 2 étoiles sorties (1-12)")
    p.add_argument("-d", "--date", type=date.fromisoformat,
                   help="date d'un tirage officiel à retrouver (AAAA-MM-JJ)")
    p.add_argument("-H", "--historique", nargs="?", type=int, const=date.today().year, metavar="ANNEE",
                   help="afficher tous les tirages de l'année (par défaut l'année en cours)")
    p.add_argument("-s", "--simuler", action="store_true",
                   help="avec --historique : retrouver par simulation tous les tirages de l'année")
    p.add_argument("--seed", type=int, help="graine aléatoire (pour reproduire une simulation)")
    p.add_argument("--python", action="store_true", help="forcer la version sans numpy")
    args = p.parse_args()

    if args.simuler and not args.historique:
        args.historique = date.today().year
    if args.historique:
        if args.simuler:
            simuler_historique(args.historique, args.seed, args.python)
        else:
            afficher_historique(args.historique)
        return

    numeros, etoiles = args.numeros, args.etoiles
    if not numeros and not etoiles:
        print("Récupération des résultats officiels...")
        tirage = resultats_officiels(args.date)
        if tirage:
            numeros, etoiles = tirage["numeros"], tirage["etoiles"]
            print(f"✔ Tirage officiel du {tirage['date']:%d/%m/%Y} (source : {tirage['source']})")
        else:
            print("Impossible de récupérer les résultats officiels, saisis-les à la main.")
    numeros = numeros or demander("Numéros sortis", NB_NUMEROS, MAX_NUMERO)
    etoiles = etoiles or demander("Étoiles sorties", NB_ETOILES, MAX_ETOILE)
    valider(numeros, NB_NUMEROS, MAX_NUMERO, "numéros")
    valider(etoiles, NB_ETOILES, MAX_ETOILE, "étoiles")

    print(f"\nCombinaison cible : {' - '.join(map(str, sorted(numeros)))}"
          f"  ★ {' - '.join(map(str, sorted(etoiles)))}")
    print(f"Chance par tirage : 1 sur {COMBINAISONS:,}".replace(",", " "))
    print("Tirages en cours... (Ctrl+C pour arrêter)\n")

    debut = time.time()

    def afficher(n):
        ecoule = time.time() - debut
        print(f"  {n:>13,} tirages  ({n / ecoule:,.0f}/s)".replace(",", " "), flush=True)

    try:
        if np is not None and not args.python:
            essais = simuler_numpy(masque(numeros), masque(etoiles), args.seed, afficher)
        else:
            essais = simuler_python(masque(numeros), masque(etoiles), random.Random(args.seed), afficher)
    except KeyboardInterrupt:
        print("\nArrêté. Toujours pas trouvé... c'est ça, l'EuroMillions.")
        return

    duree = time.time() - debut
    annees = essais / (2 * 52)  # 2 tirages par semaine (mardi et vendredi)
    print(f"\n🎉 Combinaison retrouvée après {fmt(essais)} tirages !")
    print(f"   Temps de calcul : {duree:.1f} s")
    print(f"   En vrai, à 2 tirages par semaine, il aurait fallu jouer ~{fmt(annees)} ans.")
    print(f"   À 2,50 € la grille, ça fait {fmt(essais * 2.5)} € dépensés.")


if __name__ == "__main__":
    main()
