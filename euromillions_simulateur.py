#!/usr/bin/env python3
"""
Simulateur EuroMillions : tire des boules au hasard jusqu'à retomber
exactement sur la combinaison sortie (5 numéros + 2 étoiles).

Usage :
    python3 euromillions_simulateur.py 7 12 23 34 45 --etoiles 3 9
    python3 euromillions_simulateur.py            # demande la combinaison

Le script affiche le nombre de tirages qu'il a fallu, le temps écoulé,
et ce que cela représenterait en années de tirages réels (2 par semaine).

Probabilité de gagner le jackpot : 1 sur 139 838 160.
"""

import argparse
import random
import sys
import time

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


def simuler_numpy(cible_n, cible_e, seed, afficher, lot=200_000):
    """Version vectorisée avec numpy (beaucoup plus rapide)."""
    gen = np.random.default_rng(seed)
    poids_n = np.left_shift(np.int64(1), np.arange(1, MAX_NUMERO + 1, dtype=np.int64))
    poids_e = np.left_shift(np.int64(1), np.arange(1, MAX_ETOILE + 1, dtype=np.int64))
    essais = 0
    prochain_affichage = 5_000_000
    while True:
        # Tirage sans remise : on prend les k plus petites valeurs aléatoires.
        e = np.argpartition(gen.random((lot, MAX_ETOILE)), NB_ETOILES, axis=1)[:, :NB_ETOILES]
        ok = np.flatnonzero(poids_e[e].sum(axis=1) == cible_e)
        if ok.size:
            n = np.argpartition(gen.random((ok.size, MAX_NUMERO)), NB_NUMEROS, axis=1)[:, :NB_NUMEROS]
            gagnants = ok[poids_n[n].sum(axis=1) == cible_n]
            if gagnants.size:
                return essais + int(gagnants[0]) + 1
        essais += lot
        if essais >= prochain_affichage:
            afficher(essais)
            prochain_affichage += 5_000_000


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
    p.add_argument("--seed", type=int, help="graine aléatoire (pour reproduire une simulation)")
    p.add_argument("--python", action="store_true", help="forcer la version sans numpy")
    args = p.parse_args()

    numeros = args.numeros or demander("Numéros sortis", NB_NUMEROS, MAX_NUMERO)
    etoiles = args.etoiles or demander("Étoiles sorties", NB_ETOILES, MAX_ETOILE)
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
