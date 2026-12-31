# Validación de SIM1D

SIM1D se comparó con fórmulas exactas, con otros programas y con cálculos hechos en SCAPS-1D. Todo se puede repetir
con los archivos de esta carpeta, después de instalar con `pip install -e ".[dev]"`. La aplicación y estas comparaciones
usan el mismo núcleo y dan los mismos Voc, Jsc y FF.

| Contra qué | Casos | Mayor diferencia |
|---|---|---|
| Fórmulas con solución exacta | 34 | 0.9 % |
| Otra solución numérica de las mismas ecuaciones | 48 dispositivos al azar y 56 celdas de artículos | 0.005 mA/cm² en régimen fotovoltaico; 0.17 % en directa fuerte |
| SCAPS-1D, archivos originales | 226 resultados de 214 celdas distintas | 1.3 mV en Voc, 1.4 % en Jsc, 0.2 puntos en FF |
| SCAPS-1D, artículos de revista | 65 resultados de 60 celdas distintas | 41 dentro de 4 % en eficiencia; ver abajo los demás |
| [Sesame](https://github.com/usnistgov/sesame) (NIST) | 2 heterouniones | 0.3 % en corriente, 1 mV en Voc |

## 1. Fórmulas exactas

`python validation/exact_laws.py`

| Ley | Mayor diferencia |
|---|---|
| Resistencia de una barra y sus contactos | < 0.0001 % |
| Corriente limitada por carga espacial, con difusión | 0.81 % * |
| Diodo Schottky (emisión y difusión en serie) | 0.92 % |
| Campo superficial de Poisson-Boltzmann | 0.11 % |
| Recombinación SRH en una unión | 0.15 % |
| Voc radiativo entre 250 y 400 K | < 0.0001 % |
| Límite de Shockley-Queisser: Voc, FF y eficiencia | 0.0008 % |
| Eficiencia cuántica de una unión p-n | 0.03 % |
| Reciprocidad de Donolato en una heterounión con defectos | 0.0001 % |

\* En los tres casos de la prueba. La diferencia crece con el voltaje y llega a 1.5 % a 10 V. Es error de malla: con pasos
cuatro veces más finos baja a 0.1 %.

## 2. Otra solución de las mismas ecuaciones

`python validation/independent_solver.py [semilla] [cantidad]`, o con `articulos` en vez de los números

Las ecuaciones se programaron por segunda vez, sin reutilizar el núcleo de SIM1D, y se resolvieron con un método
distinto (`scipy.integrate.solve_bvp`). Se probaron 48 dispositivos al azar de 2 a 5 capas, entre 250 y 400 K, con
recombinación radiativa, Auger y SRH, y defectos cargados en volumen e interfaces, a 0 y 0.5 V.

- En régimen fotovoltaico, la diferencia mediana es 0.0002 mA/cm² y la mayor 0.005 mA/cm².
- En los 12 casos con mayor diferencia, una malla 10 veces más fina en SIM1D la reduce entre 60 y 100 veces. Lo que
  queda con la malla normal es error de malla.
- En 2 de los 96 puntos `solve_bvp` no convergió y no hay comparación; los dos pasan de 40 A/cm² en directa.
- También se resolvieron las 60 celdas de artículos de la sección 4: en 56 la mayor diferencia es 0.004 mA/cm², y en
  4 `solve_bvp` no convergió.

Esto verifica que las ecuaciones están bien resueltas. Que sean las mismas de SCAPS lo verifica la sección siguiente.

## 3. SCAPS-1D, con los archivos originales

La celda se lee del archivo de SCAPS y se compara con lo que SCAPS calculó, sin suponer ningún parámetro.

| Conjunto | Versión | Celdas distintas | Voc [mV] | Jsc [%] | FF [puntos] |
|---|---|---|---|---|---|
| Hamrouni et al. | 3.3.12 | 176 | 1.32 | 0.48 | 0.17 |
| Grupo de V. M. Le Corre | 3.3.07 | 37 | 1.02 | 0.11 | 0.06 |
| S. Patel | 3.3.09 | 1 | 1.33 | 1.37 | 0.01 |

![Curvas J-V y EQE de SCAPS-1D (puntos) y de SIM1D (líneas) en cuatro celdas](scaps_vs_sim1d.png)

La tabla da las mayores diferencias. Tanto ella como la figura usan SIM1D tal como se instala. Casi todas vienen de dos constantes de SCAPS:

- **kT.** SCAPS usa 0.0259 eV a 300 K; el valor correcto es 0.025852 eV. Eso mueve Voc cerca de 1 mV.
- **Espectro.** SCAPS trae un AM1.5G más viejo, con 120 puntos. SIM1D usa ASTM G173. Según el gap, la corriente
  cambia entre -2.8 y +2.0 %.

Al poner las dos constantes de SCAPS queda la diferencia numérica:

| Conjunto | Voc [mV] | Jsc [%] | FF [puntos] |
|---|---|---|---|
| Hamrouni et al. | 0.17 (1.51 con PEDOT:PSS) | 0.19 | 0.21 |
| Grupo de V. M. Le Corre | 0.13 | 0.02 | 0.04 |
| S. Patel | 0.38 | 0.02 | 0.03 |

- **PEDOT:PSS.** Una barrera de pocos nanómetros frena a los huecos, y esa celda tiene activado el túnel intrabanda,
  que SIM1D no incluye.
- **Patel.** El Voc que imprime SCAPS está interpolado entre puntos cada 20 mV. Interpolando mejor esos mismos puntos
  da 1.235731 V, y SIM1D da 1.235724 V.
- **Curvas completas.** En las cuatro celdas base de Hamrouni la curva J-V coincide dentro de 0.022 mA/cm² y la EQE
  dentro de 0.5 puntos.

Cómo repetirlo:

```bash
python validation/scaps_hamrouni.py                      # datos incluidos
git clone https://github.com/VMLC-PV/PVLC
python validation/scaps_lecorre.py PVLC
python validation/scaps_compare.py CELDA.def CURVA.iv    # cualquier celda propia de SCAPS
```

`scaps_hamrouni.py` y `scaps_compare.py` también reciben el archivo del espectro de SCAPS, y entonces usan sus
constantes. Ese archivo (`AM1_5G 1 sun.spe`) viene con SCAPS y no se incluye aquí.

## 4. SCAPS-1D, a partir de artículos

`python validation/articles.py`

Son 65 resultados de diez artículos (60 celdas distintas), elegidos por traer la tabla de parámetros y no por
coincidir. Un artículo nunca dice todo, y lo que falta se llenó con reglas fijadas antes de simular (están en el
archivo).

| Artículo | Resultados | Error en la eficiencia |
|---|---|---|
| [InPbI₃](https://doi.org/10.1186/s11671-026-04914-x) | 1 | -0.4 % |
| [CsSnI₃/rGO](https://doi.org/10.1038/s41598-023-42447-w) | 6 | +2.7 a +3.1 % |
| [MASnI₃](https://doi.org/10.1039/d5ra07200j) | 5 | -0.5 a +3.4 %; +8.5 % con CdS |
| [CsCdI₃](https://doi.org/10.1039/d5ra05441a) | 6 | +2.9 a +3.2 %; -17.6 % con LBSO |
| [FAPbI₃/C60](https://doi.org/10.1039/d6ra02657e) | 1 | +3.0 % |
| [CdTe y FeSi₂](https://doi.org/10.1016/j.heliyon.2024.e27994) | 2 | +3.4 %; -27.7 % con FeSi₂ |
| [MAPbI₃ 3D/2D](https://doi.org/10.1039/d6ra09961k) | 37 | -14.1 a +1.5 % |
| [C₂N](https://doi.org/10.1016/j.heliyon.2023.e23197) | 2 | -21.0 y -12.7 % |
| [Sb₂Se₃](https://doi.org/10.1039/d5ra04411a) | 4 | +8.1 a +57.6 % |
| [Cs₂AgBiBr₆](https://doi.org/10.1038/s41598-025-02203-8) | 1 | +166 % |

**Las que no coinciden.** En 56 de las 60 celdas el segundo solucionador dio lo mismo que SIM1D, así que ahí la
diferencia está en los datos de entrada y no en el cálculo. Las 4 que no se pudieron verificar así son CsSnI₃ con TiO₂,
Sb₂Se₃ con CdS y con SnS₂, y Cs₂AgBiBr₆; en ellas, una malla mucho más fina cambia la eficiencia 0.05 % o menos.

En tres artículos basta cambiar un dato para que coincida. El cambio se buscó después de ver la diferencia, y con lo
publicado no se puede confirmar:

| Artículo | Cambio | Error con el cambio |
|---|---|---|
| MAPbI₃ 3D/2D | Subir la movilidad de los electrones junto con la de los huecos; el artículo solo menciona la segunda | +2.9 a +4.2 % en los 25 resultados de su tabla 4; los demás siguen entre -14.1 y +2.9 % |
| C₂N | Contacto trasero que no recombina electrones; el artículo declara 10⁵ cm/s | -1.1 y +0.8 % |
| Sb₂Se₃ | Absorción 0.32 veces la que SCAPS da por defecto; el factor sale de un solo dato, ajeno a las 4 celdas | -7.2 a -1.6 % |

- **MAPbI₃ 3D/2D:** el artículo no es consistente. Con los mismos datos de entrada publica 19.22 y 20.13 % en un caso,
  y 22.45 y 21.09 % en otro.
- **Defectos repartidos en energía:** cuatro artículos los usan y aquí se pone un solo nivel. Repartirlos en 25 niveles
  cambia la eficiencia 0.1 % o menos.
- **FeSi₂:** la eficiencia publicada, 35.25 %, supera el máximo teórico para ese gap, 28.0 %.
- **Cs₂AgBiBr₆:** los autores ajustaron esa celda para que se pareciera a un experimento, y no dicen con qué valores.
- **MASnI₃ con CdS:** el artículo no da los defectos de esa interfaz. Voc y FF coinciden; la corriente no.
- **CsCdI₃ con LBSO:** sin explicar. También ahí Voc y FF coinciden y la corriente no.
- **Exceso de corriente:** en CsSnI₃, MASnI₃, CsCdI₃, FAPbI₃ y MAPbI₃ 3D/2D queda entre 0.6 y 2.5 % más de corriente que
  la publicada, incluso con el espectro de SCAPS. No está explicado. No viene de la ley de absorción: con ella SIM1D
  reproduce la generación de un archivo original de SCAPS (el de Patel) con 0.02 % de diferencia.

## 5. Robustez y portabilidad

- **Convergencia:** ningún fallo en 83 dispositivos al azar de materiales creíbles, con 7 a 60 capas. Con parámetros
  deliberadamente extremos falló en 0 de 65 con 5 capas, 3 de 23 con 10 y 4 de 11 con 20. El programa avisa.
- **Malla:** en 57 dispositivos al azar, frente a mallas mucho más finas, el 95 % queda dentro de 0.07 mV en Voc,
  0.007 mA/cm² en Jsc y 0.4 % en corriente oscura.
- **Procesador y compilador:** el núcleo da los mismos resultados compilado para Apple Silicon y para Intel/AMD
  (diferencia relativa menor que 1e-13), con Clang y con GCC 15. No hubo errores con los detectores de memoria y de
  comportamiento indefinido.
- **Sistemas:** GitHub instala SIM1D, corre las 120 pruebas y abre la ventana en Linux, Windows y macOS con cada cambio
  ([resultados](https://github.com/togomezz1/SIM1D/actions)).

## Errores que encontró esta validación

Ya están corregidos.

- La malla por defecto era demasiado gruesa para algunos dispositivos.
- La corriente de dispositivos con un solo tipo de portador tenía hasta 1.5 % de error de redondeo.
- Las gráficas de corriente mostraban un pico falso en las interfaces con defectos.
- La emisión termoiónica usaba un cuarto de la velocidad térmica. Es lo que da la teoría cinética, pero SCAPS usa la
  velocidad completa. Ahora SIM1D también, para que los resultados sean comparables.

## Datos y licencias

- `data/hamrouni_2026/`: R. Hamrouni, A. Hamrouni, C. Azzeddine y S. Benramache, Zenodo (2026),
  [10.5281/zenodo.25155359](https://doi.org/10.5281/zenodo.25155359), con licencia CC BY 4.0.
- Los archivos de [Le Corre](https://github.com/VMLC-PV/PVLC) y
  [Patel](https://github.com/sunraj-patel/perovskite-agents) no declaran licencia. Solo se citan; hay que descargarlos
  de su sitio.
- De los artículos se tomaron valores numéricos, citando la fuente.
