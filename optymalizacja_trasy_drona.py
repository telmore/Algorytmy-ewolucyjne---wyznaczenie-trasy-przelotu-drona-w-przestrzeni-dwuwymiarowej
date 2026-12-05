# -*- coding: utf-8 -*-
"""
Wielokryterialna optymalizacja trasy drona 2D (algorytm ewolucyjny DEAP).
Instalacja bibliotek: pip install deap numpy matplotlib
"""

import math
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from deap import algorithms, base, creator, tools

# =============================================================================
# 1. PARAMETRY MAPY I ALGORYTMU EWOLUCYJNEGO
# =============================================================================

START = (0.0, 0.0)
CEL = (100.0, 100.0)
N_PUNKTOW = 5              # Liczba punktów pośrednich (genotyp ma 2 * 5 = 10 liczb)

# Przeszkody twarde (strefy zakazu lotów): (x, y, promień)
PRZESZKODY_TWARDE = [
    (21.0, 80.0, 10.5),    # P1: wymusza szeroki bezpieczny objazd górą
    (52.0, 74.0, 9.0),     # P2: blokuje skrót w górnej części mapy
    (48.0, 22.0, 9.0),     # P3: kształtuje dolny korytarz kompromisowy
    (88.0, 20.0, 12.0),    # P4: domyka prawą krawędź mapy
]

# Strefy podwyższonego ryzyka / złej pogody (miękkie): (x, y, promień)
STREFY_RYZYKA = [
    (50.0, 50.0, 21.0),    # R1: duża centralna strefa burzowa na przekątnej
    (35.0, 70.0, 12.0),    # R2: strefa turbulencji między P1, P2 i R1
    (73.0, 33.0, 12.0),    # R3: strefa ryzyka na korytarzu południowo-wschodnim
]

WSPOLCZYNNIK_RYZYKA = 3.0  # Mnożnik głębokości wniknięcia w strefę ryzyka

# Parametry algorytmu ewolucyjnego
POP_SIZE = 100
NGEN = 150
TOURNSIZE = 3
CXPB = 0.8
MUTPB = 0.2
N_RUNS = 10

# Trzy warianty wag (w1 dla długości trasy D, w2 dla ryzyka R)
WARIANTY = [
    ("Trasa szybka, ale niebezpieczna", 0.9, 0.1, "#1f77b4", "-", "o"),
    ("Trasa optymalna (kompromisowa)",  0.5, 0.5, "#2ca02c", "--", "s"),
    ("Trasa bezpieczna, ale wolna",     0.1, 0.9, "#7b2cbf", "-.", "^"),
]

# =============================================================================
# 2. GEOMETRIA I FUNKCJA OCENY TRASY
# =============================================================================

def glebokosc_wnikniecia(p1, p2, cx, cy, r):
    """
    Liczy głębokość wniknięcia (overlap) odcinka P1-P2 w okrąg (cx, cy, r)
    poprzez rzutowanie środka okręgu na odcinek. Zwraca 0.0, gdy brak przecięcia.
    """
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    dlugosc_kw = dx * dx + dy * dy

    if dlugosc_kw == 0.0:
        odleglosc = math.hypot(cx - p1[0], cy - p1[1])
    else:
        # Parametr rzutu t przycięty do [0, 1], aby pozostać na odcinku P1-P2
        t = ((cx - p1[0]) * dx + (cy - p1[1]) * dy) / dlugosc_kw
        t = max(0.0, min(1.0, t))
        odleglosc = math.hypot(cx - (p1[0] + t * dx), cy - (p1[1] + t * dy))

    return max(0.0, r - odleglosc)


def dekoduj_trase(osobnik):
    """Zamienia genotyp (10 liczb) w listę 7 punktów trasy: Start + 5 pkt + Cel."""
    punkty = [(osobnik[2 * i], osobnik[2 * i + 1]) for i in range(N_PUNKTOW)]
    return [START] + punkty + [CEL]


def ocen_metryki(osobnik):
    """Zwraca (długość D, ryzyko R, kara P, liczba kolizji) dla pełnej trasy (6 odcinków)."""
    punkty = dekoduj_trase(osobnik)
    dlugosc, ryzyko, kara, kolizje = 0.0, 0.0, 0.0, 0

    for p1, p2 in zip(punkty[:-1], punkty[1:]):
        dlugosc += math.hypot(p2[0] - p1[0], p2[1] - p1[1])

        # Sprawdzenie twardych przeszkód (kara z gradientem wypychającym trasę)
        for cx, cy, r in PRZESZKODY_TWARDE:
            overlap = glebokosc_wnikniecia(p1, p2, cx, cy, r)
            if overlap > 0.0:
                kolizje += 1
                kara += 10000.0 + overlap * 500.0

        # Sprawdzenie miękkich stref ryzyka
        for cx, cy, r in STREFY_RYZYKA:
            overlap = glebokosc_wnikniecia(p1, p2, cx, cy, r)
            if overlap > 0.0:
                ryzyko += overlap * WSPOLCZYNNIK_RYZYKA

    return dlugosc, ryzyko, kara, kolizje

# =============================================================================
# 3. KONFIGURACJA DEAP I URUCHOMIENIE EKSPERYMENTÓW
# =============================================================================

creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
creator.create("Individual", list, fitness=creator.FitnessMin)


def przytnij_granice(dol, gora):
    """Dekorator ograniczający wszystkie geny osobników do przedziału [dol, gora]."""
    def dekorator(func):
        def wrapper(*args, **kwargs):
            potomstwo = func(*args, **kwargs)
            for osobnik in potomstwo:
                for i in range(len(osobnik)):
                    osobnik[i] = max(dol, min(gora, osobnik[i]))
            return potomstwo
        return wrapper
    return dekorator


def uruchom_ewolucje(w1, w2, seed):
    """Jedno uruchomienie algorytmu ewolucyjnego dla zadanych wag i ziarna."""
    random.seed(seed)
    np.random.seed(seed)

    toolbox = base.Toolbox()
    toolbox.register("gen", random.uniform, 0.0, 100.0)
    toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.gen, n=2 * N_PUNKTOW)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    def funkcja_celu(osobnik):
        D, R, P, _ = ocen_metryki(osobnik)
        return (w1 * D + w2 * R + P,)

    toolbox.register("evaluate", funkcja_celu)
    toolbox.register("select", tools.selTournament, tournsize=TOURNSIZE)
    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register("mutate", tools.mutGaussian, mu=0.0, sigma=5.0, indpb=0.2)

    # Przycinanie współrzędnych do [0.0, 100.0] po krzyżowaniu i mutacji
    toolbox.decorate("mate", przytnij_granice(0.0, 100.0))
    toolbox.decorate("mutate", przytnij_granice(0.0, 100.0))

    # Statystyki zbierane w każdym pokoleniu: min, avg, max
    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("min", np.min)
    stats.register("avg", np.mean)
    stats.register("max", np.max)

    pop = toolbox.population(n=POP_SIZE)
    hof = tools.HallOfFame(1)
    _, log = algorithms.eaSimple(
        pop, toolbox, cxpb=CXPB, mutpb=MUTPB, ngen=NGEN,
        stats=stats, halloffame=hof, verbose=False,
    )

    najlepszy = list(hof[0])
    D, R, P, kolizje = ocen_metryki(najlepszy)
    return {
        "osobnik": najlepszy,
        "fitness": hof[0].fitness.values[0],
        "D": D, "R": R, "P": P, "kolizje": kolizje,
        "min": np.array(log.select("min")),
        "avg": np.array(log.select("avg")),
        "max": np.array(log.select("max")),
    }

# =============================================================================
# 4. WYKRESY (300 DPI) I PODSUMOWANIE W KONSOLI
# =============================================================================

def rysuj_mape(wyniki):
    """Zapisuje mapę 2D z przeszkodami, strefami ryzyka i najlepszymi trasami."""
    fig, ax = plt.subplots(figsize=(9, 8.5), dpi=300)

    # Miękkie strefy ryzyka
    for i, (cx, cy, r) in enumerate(STREFY_RYZYKA, 1):
        etykieta = "Strefy podwyższonego ryzyka (R1–R3)" if i == 1 else None
        ax.add_patch(Circle((cx, cy), r, fc="#ff9f1c", ec="#d97706", alpha=0.3, ls="--", lw=1.5, label=etykieta))
        ox, oy = (-8, 7) if i == 1 else (0, 0)
        ax.text(cx + ox, cy + oy, f"R{i}", color="#9a3412", ha="center", va="center", fontweight="bold")

    # Twarde przeszkody
    for i, (cx, cy, r) in enumerate(PRZESZKODY_TWARDE, 1):
        etykieta = "Przeszkody twarde / zakaz lotów (P1–P4)" if i == 1 else None
        ax.add_patch(Circle((cx, cy), r, fc="#e63946", ec="#9b1b26", alpha=0.78, hatch="///", lw=1.6, label=etykieta, zorder=4))
        ax.text(cx, cy, f"P{i}", color="white", ha="center", va="center", fontweight="bold", zorder=5)

    # Najlepsze trasy dla każdego z 3 wariantów
    for nazwa, w1, w2, kolor, styl, marker in WARIANTY:
        best = wyniki[nazwa]["best"]
        punkty = dekoduj_trase(best["osobnik"])
        xs, ys = zip(*punkty)
        opis = f"{nazwa} (w1={w1}, w2={w2}) | D={best['D']:.1f}, R={best['R']:.1f}"
        ax.plot(xs, ys, color=kolor, ls=styl, lw=2.4, marker=marker, markersize=6, label=opis, zorder=6)

    # Start i Cel
    ax.scatter(*START, color="#15803d", edgecolors="black", s=140, marker="D", zorder=8)
    ax.scatter(*CEL, color="#b91c1c", edgecolors="black", s=200, marker="*", zorder=8)
    ax.annotate("START (0,0)", START, xytext=(8, -5), color="#14532d", fontweight="bold")
    ax.annotate("CEL (100,100)", CEL, xytext=(73, 93), color="#7f1d1d", fontweight="bold")

    ax.set_xlim(-4, 104)
    ax.set_ylim(-7, 104)
    ax.set_aspect("equal")
    ax.set_xlabel("Współrzędna X [m]")
    ax.set_ylabel("Współrzędna Y [m]")
    ax.set_title("Wielokryterialna optymalizacja trasy drona 2D (DEAP)", fontweight="bold")
    ax.grid(True, ls=":", alpha=0.7)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), fontsize=9)
    plt.tight_layout()
    plt.savefig("mapa_tras_drona.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def rysuj_zbieznosc(wyniki):
    """Zapisuje uśrednione wykresy zbieżności (min, avg, max ± std) z 10 uruchomień."""
    pokolenia = np.arange(NGEN + 1)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=300)

    for ax, (nazwa, w1, w2, kolor, _, _) in zip(axes, WARIANTY):
        runs = wyniki[nazwa]["runs"]
        krzywe = [
            ("max", "#d62828", "Najgorszy (max)"),
            ("avg", "#f77f00", "Średni (avg)"),
            ("min", kolor,     "Najlepszy (min)"),
        ]
        for klucz, c, etykieta in krzywe:
            macierz = np.array([r[klucz] for r in runs])
            srednia, odch = macierz.mean(axis=0), macierz.std(axis=0)
            dol = np.maximum(srednia - odch, macierz.min(axis=0))
            ax.plot(pokolenia, srednia, color=c, lw=2, label=etykieta)
            ax.fill_between(pokolenia, dol, srednia + odch, color=c, alpha=0.18)

        ax.set_yscale("log")
        ax.set_title(f"{nazwa}\n(w1={w1}, w2={w2})", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Numer pokolenia")
        ax.grid(True, which="both", ls=":", alpha=0.6)
        ax.legend(fontsize=8.5)

    axes[0].set_ylabel("Wartość funkcji celu F(x) [skala logarytmiczna]")
    fig.suptitle(f"Zbieżność algorytmu ewolucyjnego (średnia ± std z {N_RUNS} uruchomień)", fontweight="bold")
    plt.tight_layout()
    plt.savefig("wykresy_zbieznosci.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def wypisz_podsumowanie(wyniki):
    """Wypisuje czytelne zestawienie liczbowe dla sprawozdania."""
    print("=" * 80)
    print(" PODSUMOWANIE WYNIKÓW – OPTYMALIZACJA TRASY DRONA 2D (DEAP, 10 uruchomień)")
    print("=" * 80)
    for nazwa, w1, w2, *_ in WARIANTY:
        runs = wyniki[nazwa]["runs"]
        best = wyniki[nazwa]["best"]
        fits = [r["fitness"] for r in runs]
        bezkolizyjne = sum(r["kolizje"] == 0 for r in runs)

        print(f"\n>>> {nazwa} (w1={w1}, w2={w2})")
        print(f"  Fitness (10 uruch.): średni = {np.mean(fits):.2f} ± {np.std(fits):.2f} | najlepszy = {best['fitness']:.2f}")
        print(f"  Najlepsza trasa:     długość D = {best['D']:.2f} | ryzyko R = {best['R']:.2f}")
        print(f"  Weryfikacja kolizji: kolizje = {best['kolizje']} (kara P = {best['P']:.2f}) | bezkolizyjne uruchomienia: {bezkolizyjne}/{N_RUNS}")

    print("\n" + "=" * 80)
    print("Zapisano wykresy: mapa_tras_drona.png oraz wykresy_zbieznosci.png (300 DPI)")


def main():
    wyniki = {}
    for nazwa, w1, w2, *_ in WARIANTY:
        runs = [uruchom_ewolucje(w1, w2, seed=42 + i) for i in range(N_RUNS)]
        wyniki[nazwa] = {"runs": runs, "best": min(runs, key=lambda r: r["fitness"])}

    rysuj_mape(wyniki)
    rysuj_zbieznosc(wyniki)
    wypisz_podsumowanie(wyniki)


if __name__ == "__main__":
    main()
