"""Interferencia de la luz en pilas de capas al azar, frente al paquete tmm de S. J. Byrnes (arXiv:1603.02720).

    pip install tmm
    python validation/interference.py [semilla] [cantidad]

Compara la reflectancia, la transmitancia y lo que absorbe cada capa entre 350 y 1100 nm. En las pilas de capas
delgadas también compara el perfil dentro de cada una.
"""

from __future__ import annotations

import sys

import numpy as np
import tmm

from sim1d.optics import Slab, interference

WL = np.linspace(350.0, 1100.0, 16)
PARTS = 11  # tramos en que se divide cada capa


def random_stack(rng, thick_layers):
    """Índices, espesores [nm] y tipo de cada capa. Las gruesas son casi transparentes, como el vidrio."""
    kind = [thick_layers and rng.random() < 0.35 for _ in range(rng.integers(1, 8))]
    n = [rng.uniform(1.3, 4.0) + 1j * 10 ** (rng.uniform(-9, -6) if t else rng.uniform(-4, 0)) for t in kind]
    return n, [10 ** (rng.uniform(4.5, 6.5) if t else rng.uniform(0.5, 3)) for t in kind], kind


def compare(n, d, thick):
    """Mayor diferencia en R, T, lo que absorbe cada capa y el perfil dentro de ellas."""
    slabs = [Slab(np.full((len(WL), 1), a), np.linspace(0, 1e-7 * b, PARTS + 1), np.arange(k * PARTS, (k + 1) * PARTS))
             for k, (a, b) in enumerate(zip(n, d))]
    absorbed, R, T = interference(slabs, WL, PARTS * len(n))
    layers = absorbed.reshape(len(WL), len(n), PARTS)
    worst = np.zeros(4)
    for i, w in enumerate(WL):
        stack, depth = [1, *n, 1], [np.inf, *d, np.inf]
        if any(thick):
            ref = tmm.inc_tmm("s", stack, depth, ["i", *("i" if t else "c" for t in thick), "i"], 0, w)
            each, profile = tmm.inc_absorp_in_each_layer(ref)[1:-1], 0.0
        else:
            ref = tmm.coh_tmm("s", stack, depth, 0, w)
            each = tmm.absorp_in_each_layer(ref)[1:-1]
            flux = np.array([[tmm.position_resolved(k + 1, x, ref)["poyn"] for x in np.linspace(0, b, PARTS + 1)] for k, b in enumerate(d)])
            profile = np.abs(-np.diff(flux, axis=1) - layers[i]).max()
        worst = np.maximum(worst, [abs(R[i] - ref["R"]), abs(T[i] - ref["T"]), np.abs(layers[i].sum(axis=1) - each).max(), profile])
    return worst


if __name__ == "__main__":
    seed, count = (int(a) for a in (sys.argv[1:] + ["1", "60"][len(sys.argv) - 1:])[:2])
    rng = np.random.default_rng(seed)
    print(f"{'mayor diferencia (fracción de la luz)':42s} {'R':>9s} {'T':>9s} {'por capa':>9s} {'perfil':>9s}")
    for name, thick in (("capas delgadas", False), ("con capas gruesas", True)):
        worst = np.max([compare(*random_stack(rng, thick)) for _ in range(count)], axis=0)
        print(f"{f'{count} pilas, {name}':42s} " + " ".join(f"{x:9.1e}" for x in worst))
