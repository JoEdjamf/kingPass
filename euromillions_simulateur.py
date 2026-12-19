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
    python3 euromillions_simulateur.py --historique --graphique # graphique des numéros les plus sortis
    python3 euromillions_simulateur.py --grille            # 1 grille avec des numéros de 32 à 50
    python3 euromillions_simulateur.py --grille 5 --min 40 # 5 grilles avec des numéros de 40 à 50
    python3 euromillions_simulateur.py --tester            # les « numéros les plus sortis » gagnent-ils plus ?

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
import secrets
import sys
import time
import urllib.request
from collections import Counter
from functools import lru_cache
from math import comb
from datetime import date, datetime, timedelta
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


@lru_cache(maxsize=None)  # une seule fois par adresse (les erreurs ne sont pas gardées)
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


def plus_sortis(freq, nb):
    """Les nb valeurs les plus sorties, plus celles ex æquo avec la dernière."""
    classement = sorted(freq.items(), key=lambda x: (-x[1], x[0]))
    if len(classement) <= nb:
        return classement
    seuil = classement[nb - 1][1]
    return [(v, c) for v, c in classement if c >= seuil]


def barres_terminal(freq, maxi, titre, nb_lignes):
    """Graphique en barres horizontales pour le terminal (les plus sortis en haut)."""
    print(f"\n  {titre}")
    if not freq:
        return
    haut = max(freq.values())
    largeur = 40
    classement = sorted(range(1, maxi + 1), key=lambda v: (-freq.get(v, 0), v))[:nb_lignes]
    for v in classement:
        c = freq.get(v, 0)
        huitiemes = round(c / haut * largeur * 8)
        barre = "█" * (huitiemes // 8) + ("", "▏", "▎", "▍", "▌", "▋", "▊", "▉")[huitiemes % 8]
        print(f"  {v:3d} │{barre:<{largeur}} {c}")


def afficher_historique(annee, graphique=False):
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
          + ", ".join(f"{n} ({c}x)" for n, c in plus_sortis(freq_n, 5)))
    print("  Étoiles les plus sorties : "
          + ", ".join(f"{e} ({c}x)" for e, c in plus_sortis(freq_e, 2)))
    if jamais:
        print(f"  Numéros jamais sortis : {', '.join(map(str, jamais))}")

    barres_terminal(freq_n, MAX_NUMERO, "Top 10 des numéros les plus sortis", 10)
    barres_terminal(freq_e, MAX_ETOILE, "Étoiles les plus sorties", 5)

    if all(t["source"] != "API EuroMillions" for t in tirages) and tirages[0]["date"] > date(annee, 1, 15):
        print("  ℹ L'API principale n'a pas répondu : la National Lottery ne couvre que les"
              " 180 derniers jours, le début de l'année peut manquer.")
    print(f"\n  Fichier d'historique : {fichier_historique(annee).name}")
    if graphique:
        fichier = generer_graphique(annee, tirages)
        print(f"  Graphique : {fichier.name}  (à ouvrir dans un navigateur)")
        try:
            import webbrowser
            webbrowser.open(fichier.resolve().as_uri())
        except Exception:
            pass


def svg_barres(freq, maxi, nb_tirages, par_tirage, titre, nb_top):
    """Graphique SVG en barres verticales : une barre par numéro, les plus sortis mis en avant."""
    L, H = 880, 300
    marge_g, marge_d, marge_h, marge_b = 36, 12, 28, 34
    zone_l, zone_h = L - marge_g - marge_d, H - marge_h - marge_b
    valeurs = [freq.get(v, 0) for v in range(1, maxi + 1)]
    attendu = nb_tirages * par_tirage / maxi
    haut = max(max(valeurs), attendu, 1)
    pas = max(1, round(haut / 4))
    graduations = list(range(0, int(haut) + pas, pas))
    haut = graduations[-1]
    y = lambda c: marge_h + zone_h * (1 - c / haut)
    col = zone_l / maxi
    largeur_barre = max(4, col - 2)  # 2 px d'espace entre les barres
    top = {v for v, c in plus_sortis(freq, nb_top) if c}

    morceaux = [f'<svg viewBox="0 0 {L} {H}" role="img" aria-label="{titre}">']
    for g in graduations:  # grille discrète
        morceaux.append(f'<line class="grille" x1="{marge_g}" x2="{L - marge_d}" y1="{y(g):.1f}" y2="{y(g):.1f}"/>'
                        f'<text class="axe" x="{marge_g - 6}" y="{y(g) + 4:.1f}" text-anchor="end">{g}</text>')
    for v, c in enumerate(valeurs, 1):
        x = marge_g + (v - 1) * col + (col - largeur_barre) / 2
        classe = "barre top" if v in top else "barre"
        if c:
            h = y(0) - y(c)
            r = min(4, h, largeur_barre / 2)  # bout arrondi de 4 px, ancré sur la base
            morceaux.append(
                f'<path class="{classe}" d="M{x:.1f},{y(0):.1f} V{y(c) + r:.1f} '
                f'Q{x:.1f},{y(c):.1f} {x + r:.1f},{y(c):.1f} H{x + largeur_barre - r:.1f} '
                f'Q{x + largeur_barre:.1f},{y(c):.1f} {x + largeur_barre:.1f},{y(c) + r:.1f} V{y(0):.1f} Z"/>')
        if v in top and c:
            morceaux.append(f'<text class="valeur" x="{x + largeur_barre / 2:.1f}" y="{y(c) - 6:.1f}" '
                            f'text-anchor="middle">{c}</text>')
        voisin_top = (v - 1 in top or v + 1 in top) and v not in top
        if maxi <= 12 or v in top or ((v == 1 or v % 5 == 0) and not voisin_top):
            morceaux.append(f'<text class="axe{" fort" if v in top else ""}" x="{x + largeur_barre / 2:.1f}" '
                            f'y="{y(0) + 16:.1f}" text-anchor="middle">{v}</text>')
        # zone de survol : toute la colonne, plus large que la barre
        morceaux.append(f'<rect class="survol" x="{marge_g + (v - 1) * col:.1f}" y="{marge_h}" '
                        f'width="{col:.1f}" height="{zone_h}" data-num="{v}" data-n="{c}"/>')
    morceaux.append(f'<line class="attendu" x1="{marge_g}" x2="{L - marge_d}" y1="{y(attendu):.1f}" y2="{y(attendu):.1f}"/>'
                    f'<title>Moyenne attendue : {attendu:.1f}</title>')
    morceaux.append(f'<line class="base" x1="{marge_g}" x2="{L - marge_d}" y1="{y(0):.1f}" y2="{y(0):.1f}"/></svg>')
    return "".join(morceaux)


def generer_graphique(annee, tirages):
    """Crée une page HTML autonome avec les fréquences des numéros et des étoiles."""
    freq_n = Counter(n for t in tirages for n in t["numeros"])
    freq_e = Counter(e for t in tirages for e in t["etoiles"])
    nb = len(tirages)
    periode = f"du {tirages[0]['date']:%d/%m/%Y} au {tirages[-1]['date']:%d/%m/%Y}"
    lignes = "".join(
        f"<tr><td>{v}</td><td>{freq_n.get(v, 0)}</td><td>{freq_e.get(v, 0) if v <= MAX_ETOILE else ''}</td></tr>"
        for v in range(1, MAX_NUMERO + 1))
    page = f"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8">
<title>EuroMillions {annee} – numéros les plus sortis</title>
<style>
  :root {{ --fond:#ffffff; --texte:#191919; --texte2:#666666; --serie:#257de0;
           --discret:#c9d6e6; --grille:#ececec; --base:#bdbdbd; }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --fond:#191919; --texte:#efefef; --texte2:#9c9c9c; --serie:#4a9af0;
             --discret:#3a4656; --grille:#2a2a2a; --base:#555555; }} }}
  body {{ background:var(--fond); color:var(--texte); font:14px/1.4 system-ui, sans-serif;
          max-width:920px; margin:32px auto; padding:0 16px; }}
  h1 {{ font-size:22px; margin:0 0 4px; }} h2 {{ font-size:16px; margin:32px 0 4px; }}
  .sous {{ color:var(--texte2); margin:0 0 8px; }}
  svg {{ width:100%; height:auto; display:block; }}
  .barre {{ fill:var(--discret); }} .barre.top {{ fill:var(--serie); }}
  .grille {{ stroke:var(--grille); }} .base {{ stroke:var(--base); }}
  .attendu {{ stroke:var(--texte2); stroke-dasharray:4 4; }}
  .axe {{ fill:var(--texte2); font-size:11px; }} .axe.fort {{ fill:var(--texte); font-weight:600; }}
  .valeur {{ fill:var(--texte); font-size:11px; font-weight:600; }}
  .survol {{ fill:transparent; cursor:default; }} .survol:hover {{ fill:var(--texte); fill-opacity:.06; }}
  #bulle {{ position:fixed; pointer-events:none; background:var(--fond); color:var(--texte);
            border:1px solid var(--base); border-radius:6px; padding:4px 8px; font-size:12px; display:none; }}
  details {{ margin-top:32px; color:var(--texte2); }}
  table {{ border-collapse:collapse; margin-top:8px; color:var(--texte); }}
  td, th {{ padding:2px 12px; text-align:right; border-bottom:1px solid var(--grille); }}
  .tirets {{ display:inline-block; width:18px; vertical-align:middle; border-top:1px dashed var(--texte2); }}
  .note {{ color:var(--texte2); font-size:12px; margin-top:24px; }}
</style></head><body>
<h1>EuroMillions {annee} : numéros les plus sortis</h1>
<p class="sous">{nb} tirages officiels, {periode}. En bleu : les 5 numéros et les 2 étoiles
les plus sortis (ex æquo inclus).</p>
<h2>Numéros (1 à 50)</h2>
<p class="sous">Nombre de sorties de chaque numéro · <span class="tirets"></span> moyenne attendue : {nb * NB_NUMEROS / MAX_NUMERO:.1f}</p>
{svg_barres(freq_n, MAX_NUMERO, nb, NB_NUMEROS, "Sorties par numéro", 5)}
<h2>Étoiles (1 à 12)</h2>
<p class="sous">Nombre de sorties de chaque étoile · <span class="tirets"></span> moyenne attendue : {nb * NB_ETOILES / MAX_ETOILE:.1f}</p>
{svg_barres(freq_e, MAX_ETOILE, nb, NB_ETOILES, "Sorties par étoile", 2)}
<details><summary>Voir le tableau des fréquences</summary>
<table><tr><th>N°</th><th>Numéro</th><th>Étoile</th></tr>{lignes}</table></details>
<p class="note">Rappel : chaque tirage est indépendant. Un numéro souvent sorti n'a pas plus de chances
de sortir au prochain tirage ; les écarts autour de la moyenne attendue sont dus au hasard.</p>
<div id="bulle"></div>
<script>
  const bulle = document.getElementById("bulle");
  document.querySelectorAll(".survol").forEach(z => {{
    z.addEventListener("mousemove", ev => {{
      const n = +z.dataset.n;
      bulle.textContent = `N° ${{z.dataset.num}} : ${{n}} sortie${{n > 1 ? "s" : ""}}`;
      bulle.style.display = "block";
      bulle.style.left = (ev.clientX + 12) + "px"; bulle.style.top = (ev.clientY - 28) + "px";
    }});
    z.addEventListener("mouseleave", () => bulle.style.display = "none");
  }});
</script>
</body></html>
"""
    fichier = Path(__file__).with_name(f"graphique_euromillions_{annee}.html")
    fichier.write_text(page, encoding="utf-8")
    return fichier


def generer_grilles(nb, minimum):
    """
    Génère nb grilles différentes, avec des numéros de minimum à 50.
    Au-dessus de 31, on évite les dates de naissance, très jouées : ça ne change
    pas les chances de gagner, mais en cas de gain on le partage moins.
    """
    if not 1 <= minimum <= MAX_NUMERO - NB_NUMEROS + 1:
        sys.exit(f"Erreur : --min doit être entre 1 et {MAX_NUMERO - NB_NUMEROS + 1}.")
    rng = secrets.SystemRandom()  # vrai hasard du système, pas de graine
    pop_n, pop_e = range(minimum, MAX_NUMERO + 1), range(1, MAX_ETOILE + 1)
    possibles = comb(len(pop_n), NB_NUMEROS) * comb(MAX_ETOILE, NB_ETOILES)
    if nb > possibles:
        sys.exit(f"Erreur : il n'existe que {fmt(possibles)} grilles différentes avec des numéros"
                 f" de {minimum} à {MAX_NUMERO}.")

    grilles = set()
    while len(grilles) < nb:
        grilles.add((tuple(sorted(rng.sample(pop_n, NB_NUMEROS))),
                     tuple(sorted(rng.sample(pop_e, NB_ETOILES)))))

    print(f"\n  {nb} grille{'s' if nb > 1 else ''} EuroMillions, numéros de {minimum} à {MAX_NUMERO}\n")
    for i, (nums, etoiles) in enumerate(sorted(grilles), 1):
        print(f"  {i:3d}.  {' - '.join(f'{n:2d}' for n in nums)}   ★ {' - '.join(f'{e:2d}' for e in etoiles)}")
    print(f"\n  Chaque grille : 1 chance sur {fmt(COMBINAISONS)} de gagner le jackpot,"
          " comme n'importe quelle autre.")
    if nb > 1:
        print(f"  Avec {nb} grilles : {nb} chances sur {fmt(COMBINAISONS)}, pour {fmt_euros(nb * 2.5)} par tirage.")
    print("  Joue seulement ce que tu peux te permettre de perdre.")


def fmt_euros(montant):
    return f"{montant:,.2f} €".replace(",", " ").replace(".", ",")


# --------------------------------------------------------------------------
# Test des stratégies sur les tirages passés
# --------------------------------------------------------------------------

# Rangs de gain EuroMillions : (bons numéros, bonnes étoiles) -> rang (1 = jackpot)
RANGS = {(5, 2): 1, (5, 1): 2, (5, 0): 3, (4, 2): 4, (4, 1): 5, (3, 2): 6, (4, 0): 7,
         (2, 2): 8, (3, 1): 9, (3, 0): 10, (1, 2): 11, (2, 1): 12, (2, 0): 13}


def tirages_simules(nb, seed):
    """Tirages parfaitement équitables, pour tester sans internet."""
    rng = random.Random(seed)
    debut = date(2004, 2, 13)
    return [{"date": debut + timedelta(days=3 * i + i // 2),  # ~2 tirages par semaine
             "numeros": sorted(rng.sample(range(1, MAX_NUMERO + 1), NB_NUMEROS)),
             "etoiles": sorted(rng.sample(range(1, MAX_ETOILE + 1), NB_ETOILES))}
            for i in range(nb)]


def choisir(freq, maxi, nb, sens):
    """Les nb valeurs les plus (sens=-1) ou les moins (sens=+1) sorties ; égalité -> plus petit numéro."""
    return sorted(range(1, maxi + 1), key=lambda v: (sens * freq.get(v, 0), v))[:nb]


def tester_strategies(tirages, seed=None, echauffement=50, hasard_par_tirage=200):
    """
    Rejoue chaque tirage passé : avant chaque tirage, chaque stratégie choisit
    sa grille en ne regardant QUE les tirages précédents, puis on compte ses bons numéros.
    """
    rng = random.Random(seed)
    pop_n, pop_e = range(1, MAX_NUMERO + 1), range(1, MAX_ETOILE + 1)
    noms = ["Les plus sortis", "Les moins sortis (« en retard »)", "Grille fixe (1-2-3-4-5 ★ 1-2)",
            "Au hasard"]
    stats = {nom: {"grilles": 0, "numeros": 0, "etoiles": 0, "gagnantes": 0, "rangs": Counter()}
             for nom in noms}
    freq_n, freq_e = Counter(), Counter()

    def noter(nom, nums, etoiles, tirage, poids=1):
        bn = len(set(nums) & set(tirage["numeros"]))
        be = len(set(etoiles) & set(tirage["etoiles"]))
        st = stats[nom]
        st["grilles"] += poids
        st["numeros"] += bn * poids
        st["etoiles"] += be * poids
        if (bn, be) in RANGS:
            st["gagnantes"] += poids
            st["rangs"][RANGS[(bn, be)]] += poids

    for i, t in enumerate(tirages):
        if i >= echauffement:
            noter(noms[0], choisir(freq_n, MAX_NUMERO, 5, -1), choisir(freq_e, MAX_ETOILE, 2, -1), t)
            noter(noms[1], choisir(freq_n, MAX_NUMERO, 5, +1), choisir(freq_e, MAX_ETOILE, 2, +1), t)
            noter(noms[2], [1, 2, 3, 4, 5], [1, 2], t)
            for _ in range(hasard_par_tirage):  # beaucoup de grilles au hasard : moyenne plus fiable
                noter(noms[3], rng.sample(pop_n, 5), rng.sample(pop_e, 2), t, poids=1 / hasard_par_tirage)
        freq_n.update(t["numeros"])
        freq_e.update(t["etoiles"])
    return stats


def afficher_test(depuis, nb_simules, seed):
    if nb_simules:
        tirages = tirages_simules(nb_simules, seed)
        origine = f"{fmt(len(tirages))} tirages SIMULÉS (parfaitement équitables)"
    else:
        print(f"Récupération des tirages officiels depuis {depuis}...")
        tirages = []
        for annee in range(depuis, date.today().year + 1):
            tirages += tirages_annee(annee, bavard=False)
        if len(tirages) < 100:
            print(f"Seulement {len(tirages)} tirages officiels récupérés : pas assez pour un test fiable.")
            print("Vérifie ta connexion internet, ou lance le test sur des tirages simulés :")
            print("    python3 euromillions_simulateur.py --tester --simules 2000")
            return
        origine = (f"{fmt(len(tirages))} tirages officiels, du {tirages[0]['date']:%d/%m/%Y}"
                   f" au {tirages[-1]['date']:%d/%m/%Y}")

    echauffement = 50
    stats = tester_strategies(tirages, seed, echauffement)
    nb_joues = len(tirages) - echauffement
    # Ce qu'on attend en théorie de n'importe quelle grille :
    attendu_n, attendu_e = NB_NUMEROS * NB_NUMEROS / MAX_NUMERO, NB_ETOILES * NB_ETOILES / MAX_ETOILE

    print(f"\n  Test sur {origine}")
    print(f"  Chaque stratégie joue 1 grille à chacun des {fmt(nb_joues)} derniers tirages,")
    print("  en ne connaissant que les tirages d'avant (comme un vrai joueur).\n")
    print(f"  {'Stratégie':<34} {'Bons n°':>8} {'Bonnes ★':>9} {'Grilles gagnantes':>18}  Meilleur gain")
    print("  " + "─" * 86)
    for nom, st in stats.items():
        g = st["grilles"]
        meilleur = f"rang {min(st['rangs'])}" if st["rangs"] else "aucun"
        if nom == "Au hasard":
            meilleur = "—"
        print(f"  {nom:<34} {st['numeros'] / g:>8.3f} {st['etoiles'] / g:>9.3f}"
              f" {st['gagnantes'] / g:>17.1%}  {meilleur}")
    print("  " + "─" * 86)
    print(f"  {'Théorie (n’importe quelle grille)':<34} {attendu_n:>8.3f} {attendu_e:>9.3f} {'≈ 7,7 %':>18}")
    print("""
  Bons n° / Bonnes ★ : moyenne par grille. Grilles gagnantes : au moins le dernier rang
  (2 bons numéros, ou 1 numéro + 2 étoiles). Rang 1 = jackpot, rang 13 = plus petit gain.

  Les écarts entre stratégies ne sont que du bruit : relance avec une autre période
  ou un autre --seed, et le classement change. Aucune ne bat le hasard durablement.""")


def demander(message, nb, maxi):
    try:
        saisie = input(f"{message} ({nb} nombres entre 1 et {maxi}, séparés par des espaces) : ")
    except EOFError:
        sys.exit("\nErreur : aucune combinaison saisie (donne-la en arguments, ex. 7 12 23 34 45 -e 3 9).")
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
    p.add_argument("-g", "--graphique", action="store_true",
                   help="avec --historique : créer un graphique HTML des numéros les plus sortis")
    p.add_argument("-s", "--simuler", action="store_true",
                   help="avec --historique : retrouver par simulation tous les tirages de l'année")
    p.add_argument("-T", "--tester", action="store_true",
                   help="tester les stratégies (plus sortis, en retard, hasard) sur les tirages passés")
    p.add_argument("--depuis", type=int, default=2004, metavar="ANNEE",
                   help="avec --tester : première année de tirages officiels (2004 par défaut)")
    p.add_argument("--simules", type=int, metavar="NB",
                   help="avec --tester : utiliser NB tirages simulés au lieu des vrais (sans internet)")
    p.add_argument("-G", "--grille", nargs="?", type=int, const=1, metavar="NB",
                   help="générer NB grilles au hasard (1 par défaut), numéros au-dessus de 31")
    p.add_argument("--min", type=int, default=32, metavar="N",
                   help="avec --grille : plus petit numéro autorisé (32 par défaut)")
    p.add_argument("--seed", type=int, help="graine aléatoire (pour reproduire une simulation)")
    p.add_argument("--python", action="store_true", help="forcer la version sans numpy")
    args = p.parse_args()

    if args.tester:
        afficher_test(args.depuis, args.simules, args.seed)
        return
    if args.grille is not None:
        if args.grille < 1:
            sys.exit("Erreur : le nombre de grilles doit être au moins 1.")
        generer_grilles(args.grille, args.min)
        return
    if (args.simuler or args.graphique) and not args.historique:
        args.historique = date.today().year
    if args.historique:
        if args.simuler:
            simuler_historique(args.historique, args.seed, args.python)
        else:
            afficher_historique(args.historique, args.graphique)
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
