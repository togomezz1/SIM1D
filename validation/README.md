# Validación de SIM1D

SIM1D se comparó con fórmulas exactas, con otros programas y con cálculos hechos en SCAPS-1D. Todo se puede repetir
con los archivos de esta carpeta, después de instalar con `pip install -e ".[dev]"`. La aplicación y estas comparaciones
usan el mismo núcleo y dan los mismos Voc, Jsc y FF.

| Contra qué | Casos | Mayor diferencia |
|---|---|---|
| Fórmulas con solución exacta, modelo básico | 34 | 0.9 % |
| Fórmulas con solución exacta, opciones | 45 | 1.9 %; en una, 7 %, por un límite del modelo |
| Otra solución numérica de las mismas ecuaciones | 48 dispositivos al azar y 56 celdas de artículos | 0.005 mA/cm² en régimen fotovoltaico; 0.17 % en directa fuerte |
| SCAPS-1D, archivos originales | 226 resultados de 214 celdas distintas | 1.3 mV en Voc, 1.4 % en Jsc, 0.2 puntos en FF |
| SCAPS-1D, artículos de revista | 65 resultados de 60 celdas distintas | 41 dentro de 4 % en eficiencia; ver abajo los demás |
| [Sesame](https://github.com/usnistgov/sesame) (NIST) | 2 heterouniones | 0.3 % en corriente, 1 mV en Voc |
| [IonMonger](https://github.com/PerovskiteSCModelling/IonMonger), iones móviles | Una curva de ida y vuelta | 0.013 mA/cm² y 0.04 mV en Voc |
| [tmm](https://pypi.org/project/tmm/), interferencia | 120 pilas de capas al azar | 2·10⁻⁷ de la luz |
| [Tesis de Gloeckler](https://mountainscholar.org/bitstreams/5c444f91-5471-4e22-bcc7-d8928d77ffbe/download), CIGS gradual | 7 celdas | 0.2 puntos en eficiencia |

## 1. Fórmulas exactas

### Modelo básico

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

### Opciones

`python validation/exact_laws_steady.py`

| Ley | Con qué se compara | Mayor diferencia |
|---|---|---|
| Gap según la temperatura | Crecimiento medido de ni en el silicio, de 250 a 340 K ([Misiakos y Tsamakis, 1993](https://doi.org/10.1063/1.354551)) | 6.9 % |
| Gap según el dopaje | Minoritarios con la fórmula de [Klaassen](https://doi.org/10.1016/0038-1101%2892%2990051-D) | < 0.0001 % |
| Fermi-Dirac | Nivel de Fermi, minoritarios y producto np con la integral F½ | < 0.0001 % |
| Barra degenerada | Resistencia de la barra aunque haya un campo interno | 0.04 % |
| Composición gradual | Recolección con un cuasi-campo constante | 0.11 % |
| Defectos distribuidos | Integral de SRH sobre la energía | 0.0003 % |
| Resistencias externas | Ley de Ohm y de Kirchhoff | < 0.0001 % |
| Túnel en un contacto | Integral de Tsu-Esaki | 0.07 % |
| Barrera de 2 nm | La misma integral, más lo que pasa por encima | 0.006 % |
| Túnel de banda a banda | Fórmula de Kane en un campo uniforme | 0.02 % |
| Tándem | Suma de los voltajes de sus dos celdas | < 0.0001 % |
| Interferencia | Placa gruesa, fórmula de Airy, cuarto de onda y Beer-Lambert | 0.002 % |

`python validation/exact_laws_dynamic.py`

| Ley | Con qué se compara | Mayor diferencia |
|---|---|---|
| Mott-Schottky | El dopaje y el potencial interno que se pusieron | 0.31 % |
| Defecto profundo | Capacitancia a baja frecuencia y frecuencia del escalón | 1.04 % |
| Capacitancia según la frecuencia | Transformada de Fourier de la respuesta a un escalón de voltaje | 0.03 % |
| Conductancia a 1 Hz | Pendiente de la curva J-V, con túnel | 0.03 % |
| Portadores al apagar la luz | Primer modo de difusión | 0.006 % |
| Voltaje al apagar la luz | Recta de pendiente -kT/qτ | 1.9 % |
| Doble capa iónica | Poisson-Boltzmann para iones | 0.09 % |
| Relajación de los iones | Tiempo de cargar las dos capas de Debye | 0.67 % |
| Número de iones | No cambia | exacto |

Donde la diferencia pasa de 0.2 % la causa está en la fórmula, que es aproximada, y no en el cálculo. La mayor, 6.9 %, es un límite del
modelo: las masas efectivas del silicio crecen con la temperatura, y SIM1D, como SCAPS, solo usa Nc y Nv proporcionales a T^1.5.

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
| Hamrouni et al. | 0.17 | 0.19 | 0.21 |
| Grupo de V. M. Le Corre | 0.13 | 0.02 | 0.04 |
| S. Patel | 0.38 | 0.02 | 0.03 |

- **PEDOT:PSS.** Las celdas de Hamrouni tienen activado el túnel dentro de cada banda. Solo se nota en esta, donde una
  barrera de pocos nanómetros frena a los huecos: la diferencia en Voc es 0.10 mV, y sin túnel sería 1.51 mV.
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

## 5. Otros programas

- **Sesame** (`tests/test_sesame.py`). No incluye emisión termoiónica en las interfaces, así que en SIM1D se puso una velocidad térmica muy
  grande para que esa barrera desapareciera. En dos heterouniones, las curvas a oscuras y con luz coinciden dentro de 0.3 %, y Voc, dentro de 1 mV.
- **IonMonger** (`python validation/ionmonger.py simulation_2.0.mat`). Simula en MATLAB celdas de perovskita con vacantes móviles, con otro método en el espacio
  y otro en el tiempo. Se repite la simulación de referencia de su repositorio, un barrido de 1.2 V a 0 y de vuelta a 0.1 V/s:

  | | Bajando, SIM1D | Bajando, IonMonger | Subiendo, SIM1D | Subiendo, IonMonger |
  |---|---|---|---|---|
  | Voc (V) | 1.08157 | 1.08157 | 1.01281 | 1.01277 |
  | Potencia máxima (mW/cm²) | 21.0452 | 21.0443 | 14.4832 | 14.4852 |
  | Mayor diferencia de corriente (mA/cm²) | 0.0028 | | 0.0132 | |

  La densidad de vacantes se comparó en los 120 099 puntos del archivo: la mayor diferencia es 0.07 %.
- **tmm** (`python validation/interference.py`). Calcula la óptica de capas con otro planteamiento. En 60 pilas al azar de capas delgadas, la reflexión, la transmisión y
  la absorción de cada capa coinciden en 14 cifras. En otras 60 con capas gruesas, dentro de 2·10⁻⁷ de la luz.
- **Tesis de Gloeckler** (`python validation/cigs_gloeckler.py`). Siete celdas de CIGS, cuatro de ellas con el gap cambiando con la profundidad. La eficiencia coincide dentro de 0.2 puntos donde la
  tesis la da. Dos datos de entrada no están completos en ella, y el programa dice cómo se fijaron: uno, un tiempo de vida, se ajustó con las dos primeras celdas uniformes.

## 6. Robustez y portabilidad

- **Convergencia:** ningún fallo en 134 dispositivos al azar de materiales creíbles, con 7 a 60 capas. Tampoco en otros 164, de 4 a 15 capas, con túnel,
  gradientes, defectos distribuidos, estrechamiento del gap y Fermi-Dirac puestos al azar. Con parámetros deliberadamente extremos falló en 0 de 65
  con 5 capas, 1 de 24 con 10 y 3 de 12 con 20. El programa avisa.
- **Malla:** en 57 dispositivos al azar, frente a mallas mucho más finas, el 95 % queda dentro de 0.07 mV en Voc,
  0.007 mA/cm² en Jsc y 0.4 % en corriente oscura.
- **Procesador y compilador:** los ocho ejemplos y doce dispositivos al azar, con todas las opciones, se corrieron en el núcleo compilado para Apple Silicon
  y para Intel, y con Clang y GCC. En estado estacionario y con señal alterna los resultados coinciden en diez cifras. En el tiempo, donde el paso se elige sobre
  la marcha, en cuatro, salvo corrientes menores que 10⁻⁹ A/cm².
- **Memoria:** ningún error con los detectores de Clang (AddressSanitizer y UndefinedBehaviorSanitizer).
- **Sistemas:** GitHub instala SIM1D, corre las 201 pruebas y abre la ventana en Linux, Windows y macOS con cada cambio
  ([resultados](https://github.com/togomezz1/SIM1D/actions)).

## Errores que encontró esta validación

Ya están corregidos.

- La malla por defecto era demasiado gruesa para algunos dispositivos.
- La corriente de dispositivos con un solo tipo de portador tenía hasta 1.5 % de error de redondeo.
- Las gráficas de corriente mostraban un pico falso en las interfaces con defectos.
- La emisión termoiónica usaba un cuarto de la velocidad térmica. Es lo que da la teoría cinética, pero SCAPS usa la
  velocidad completa. Ahora SIM1D también, para que los resultados sean comparables.
- El estrechamiento del gap se sumaba completo con la estadística de Fermi-Dirac. El valor publicado ya incluye la degeneración, así que se
  contaba dos veces: 31 meV con 10²⁰ cm⁻³.
- La corriente de túnel de banda a banda saltaba hasta 45 % en voltajes aislados, porque las energías se sumaban en puntos que se movían con las bandas.
- En un tándem, el cálculo podía pasarse a otra solución de las ecuaciones, con la unión túnel bloqueada, y reportar sus parámetros.
- Con túnel entre capas de gap ancho se perdían cifras al resolver el sistema lineal, y algunos dispositivos no convergían.

## Datos y licencias

- `data/hamrouni_2026/`: R. Hamrouni, A. Hamrouni, C. Azzeddine y S. Benramache, Zenodo (2026),
  [10.5281/zenodo.25155359](https://doi.org/10.5281/zenodo.25155359), con licencia CC BY 4.0.
- Los archivos de [Le Corre](https://github.com/VMLC-PV/PVLC) y
  [Patel](https://github.com/sunraj-patel/perovskite-agents) no declaran licencia. Solo se citan; hay que descargarlos
  de su sitio.
- El archivo de referencia de IonMonger está en [su repositorio](https://github.com/PerovskiteSCModelling/IonMonger), en `Code/Tests/Data`. No se incluye
  porque su licencia es otra, AGPL-3.0.
- De los artículos y de la tesis se tomaron valores numéricos, citando la fuente.
