"""Luz descrita capa por capa, para comparar con programas y fórmulas que dan la absorción así."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sim1d import _core, optics


@dataclass
class Light:
    flux: np.ndarray       # fotones que llegan en cada longitud de onda [1/(cm^2 s)]
    alpha: list            # absorción de cada capa [1/cm]: alpha[capa][longitud de onda]
    transmission: float = 1.0
    from_left: bool = True

    def absorbed(self, s: _core.Solver) -> np.ndarray:
        """Fracción de los fotones que absorbe cada media caja, una fila por longitud de onda."""
        layer, x0, x1 = s.half_boxes()
        depth = np.array(self.alpha, dtype=float)[layer].T * (x1 - x0)
        return self.transmission * optics.beer_lambert(depth, self.from_left)

    def shine(self, s: _core.Solver) -> None:
        s.set_generation(np.asarray(self.flux, dtype=float) @ self.absorbed(s))

    def quantum_efficiency(self, s: _core.Solver) -> np.ndarray:
        return s.quantum_efficiency(self.absorbed(s).ravel())
