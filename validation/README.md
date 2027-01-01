# Validación de SIM1D

SIM1D se comparó con fórmulas exactas, con otros programas y con cálculos hechos en SCAPS-1D. Todo se puede repetir
con los archivos de esta carpeta, después de instalar con `pip install -e ".[dev]"`. La aplicación y estas comparaciones
usan el mismo núcleo y dan los mismos Voc, Jsc y FF.

| Contra qué | Casos | Mayor diferencia |
|---|---|---|
| Fórmulas con solución exacta, modelo básico | 34 | 0.9 % |
| Fórmulas con solución exacta, opciones | 65 | 1.9 %; en una, 7 %, por un límite del modelo |
| Otra solución numérica de las mismas ecuaciones | 48 dispositivos al azar y 56 celdas de artículos | 0.005 mA/cm² en régimen fotovoltaico; 0.17 % en directa fuerte |
| SCAPS-1D, archivos originales | 226 resultados de 214 celdas distintas | 1.3 mV en Voc, 1.4 % en Jsc, 0.2 puntos en FF |
| SCAPS-1D, artículos de revista | 65 resultados de 60 celdas distintas | 41 dentro de 4 % en eficiencia; ver abajo los demás |
| COMSOL, Sentaurus, Lumerical, nextnano³ y Setfos | 44 comparaciones con resultados publicados, 5 de ellas de SCAPS-1D | Menos de 0.3 % en casi todo lo que no es túnel; con túnel o iones, hasta 24 % |
| [Sesame](https://github.com/usnistgov/sesame) (NIST) | 2 heterouniones | 0.3 % en corriente, 1 mV en Voc |
| [IonMonger](https://github.com/PerovskiteSCModelling/IonMonger), iones móviles | Una curva de ida y vuelta | 0.013 mA/cm² y 0.04 mV en Voc |
| [tmm](https://pypi.org/project/tmm/), interferencia | 120 pilas de capas al azar | 2·10⁻⁷ de la luz |
| Dos dimensiones (en desarrollo) | El núcleo 1D con 8 dispositivos, 9 casos exactos y un borde de grano de COMSOL | 7·10⁻¹² frente al 1D, 0.3 % en los casos exactos, 0.7 % frente a COMSOL |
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

`python validation/exact_laws_defects.py`

| Ley | Con qué se compara | Mayor diferencia |
|---|---|---|
| Carga en equilibrio | Suma sobre los estados, para defectos de tres a cinco cargas | < 0.0001 % |
| Recombinación con varias cargas | Solución de [Decock y otros (2011)](https://scaps.elis.ugent.be/Decock%20TSF%202011.pdf), programada aparte | < 0.0001 % |
| Encender la luz | Las mismas ecuaciones con un integrador de SciPy | 0.0004 % |
| Capacitancia de un doble aceptor | Transformada de Fourier de la respuesta a un escalón de voltaje | 0.03 % |
| Túnel hacia los defectos de una capa | Integral de [Hurkx y otros (1992)](https://doi.org/10.1109/16.121690) | < 0.0001 % |
| Túnel hacia los defectos de una interfaz | La misma integral, en un campo uniforme | 0.008 % |
| Interfaz entre dos materiales | Las ecuaciones integradas aparte, con Boltzmann y con Fermi-Dirac | < 0.0001 % |
| Reciprocidad de Donolato | Con túnel hacia todos los defectos | 0.0001 % |
| Conductancia a 1 mHz | Pendiente de la curva J-V, con túnel hacia una interfaz | 0.0001 % |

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

## 5. Programas comerciales

SCAPS-1D no tiene estadística de Fermi-Dirac, interferencia, iones ni cálculos en el tiempo, y no publica un caso de cada tipo de túnel. Para esas opciones se
buscaron programas comerciales que sí los tienen. No se tuvo acceso a ellos: se tomaron resultados que ya habían publicado sus fabricantes o los autores de un
artículo, y SIM1D repitió cada caso con los mismos parámetros. Los puntos y sus fuentes están en [data/commercial](data/commercial).

```bash
python validation/commercial.py
python validation/commercial_tunnel.py
python validation/setfos.py
```

| Programa | Caso | Qué prueba | Mayor diferencia |
|---|---|---|---|
| COMSOL | [Homounión y heterounión con luz](https://github.com/usnistgov/sesame) | Modelo básico | 0.011 % |
| Sentaurus, COMSOL y SCAPS-1D | [Celda de CdS/CdTe](https://arxiv.org/abs/1806.06919) hasta 0.8 V | Modelo básico | 0.002, 0.010 y 0.041 mA/cm² |
| COMSOL | [Contacto de tungsteno sobre silicio](https://doc.comsol.com/6.4/doc/com.comsol.help.models.semicond.schottky_contact/models.semicond.schottky_contact.pdf) | Barrera de un metal | 0.06 % |
| *Medidas* | El mismo contacto: Crowell, Sarace y Sze, *Trans. Metall. Soc. AIME* 233, 478 (1965) | Barrera de un metal | 10 mV; 4 mV desde 0.07 V |
| COMSOL | [Celda de silicio](https://doc.comsol.com/6.4/doc/com.comsol.help.models.semicond.si_solar_cell_1d/models.semicond.si_solar_cell_1d.pdf) con 10¹⁹ cm⁻³ en el emisor | Fermi-Dirac | 0.06 mA/cm²; 0.05 mV en Voc |
| nextnano³ | [Barrera sobre GaAs](https://www.nextnano.com/docu/nextnano3/tutorials/schottky_barrier.html) con 10¹⁸ cm⁻³ | Fermi-Dirac | 0.09 % |
| COMSOL | [Vidrio con dos y tres capas antirreflejo](https://doc.comsol.com/6.4/doc/com.comsol.help.models.roptics.antireflective_coating_multilayer/models.roptics.antireflective_coating_multilayer.pdf) | Interferencia | 0.0002 puntos |
| SCAPS-1D | [Celda de CIGS con un defecto anfótero](https://scaps.elis.ugent.be/Decock%20TSF%202011.pdf) | Varias cargas | 0.29 % en la C-f |
| COMSOL | [Barrera de AlGaAs](https://doc.comsol.com/6.4/doc/com.comsol.help.models.semicond.heterojunction_tunneling/models.semicond.heterojunction_tunneling.pdf) a 300, 200 y 180 K | Túnel en una banda | 3 % sin túnel; con él, 5, 15 y 24 % |
| COMSOL | [Diodo túnel de germanio](https://doc.comsol.com/6.4/doc/com.comsol.help.models.semicond.tunnel_diode/models.semicond.tunnel_diode.pdf) | Túnel de banda a banda | Forma de la curva: 1.9 % del máximo |
| Lumerical | [Diodo de silicio](https://optics.ansys.com/hc/en-us/articles/360042272934-Silicon-diode) a 300, 330 y 360 K | Túnel hacia los defectos | 9, 10 y 14 % |
| Setfos | [Celda de perovskita](https://zenodo.org/records/3591889) | Iones, frecuencia y tiempo | Ver abajo |

- **Barrera de AlGaAs:** COMSOL usa otro modelo de túnel. Los autores de SCAPS ya habían visto que los dos dan corrientes
  [bastante distintas](https://scaps.elis.ugent.be/Verschraegen%20TSF%202007.pdf). Al evaluar la fórmula de COMSOL con las bandas que da SIM1D, las diferencias bajan a 0.2, 0.4 y
  1.9 %: lo demás es la fórmula. A 300 K, entre -0.6 y 0.15 V, la diferencia no pasa de 1 %.
- **Diodo túnel:** el ejemplo de COMSOL usa una fórmula simplificada que da mil veces menos corriente, así que solo se compara la forma. Con esa misma
  fórmula sobre las bandas de SIM1D, coincide dentro de 0.6 % del máximo.
- **Diodo de silicio de Lumerical:** el dopaje se leyó de una imagen, y de él depende el campo en la unión. No se ajustó nada.
- **Datos ajustados:** la generación de la celda de CdS/CdTe, que el artículo imprime con dos cifras, se fijó con la corriente a 0 V. La absorción y la
  reflexión de la de CIGS, con las dos corrientes publicadas.

Setfos simuló una misma celda de perovskita, con iones móviles y trampas, de seis maneras:

| Medida | Mayor diferencia |
|---|---|
| Capacitancia a oscuras, de 1 Hz a 3 MHz | 2.8 % |
| Capacitancia con luz, de 1 kHz a 1 MHz | 6.8 % |
| Voc con cuatro intensidades de luz | 6 mV con la mayor; 16 mV con la menor |
| Curva de ida y vuelta, a 0.5 y a 16 V/s | 5 y 9 mV cerca de Voc |
| Salto de voltaje: carga de los contactos | 2.2 % |
| Salto de voltaje: corriente mientras se mueven los iones | 19 %, cuando es menor que 6 mA/cm² |
| Salto a 1.5 y a 1.2 V: cuándo los iones abren el paso | A los 51 y 149 µs; en Setfos, 58 y 190 µs |
| Salto de voltaje: corriente después de eso | 3.1 % |
| Dos pulsos de luz | 0.8 mA/cm² al encenderla; 0.3 mA/cm² en el resto |

SIM1D reproduce todos los efectos, con diferencias mayores que en los demás casos. El artículo no dice dónde se absorbe la luz ni cuál es la resistencia del
circuito en los saltos de voltaje, y las dos cuentan. No es error de cálculo: con pasos y mallas más finas el resultado cambia menos de 0.3 %.

**Lo que no se encontró:** ningún resultado publicado, ni comercial ni de SCAPS, sirve para comparar el túnel hacia los defectos de una interfaz. Tampoco uno que
muestre por separado el estrechamiento del gap con el dopaje. Esas dos partes solo tienen las comprobaciones de la sección 1.

COMSOL, Sentaurus, Lumerical, nextnano y Setfos son marcas de sus dueños, que no tienen relación con SIM1D.

## 6. Otros programas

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

## 7. Robustez y portabilidad

- **Convergencia:** ningún fallo en 134 dispositivos al azar de materiales creíbles, con 7 a 60 capas. Tampoco en otros 164, de 4 a 15 capas, con túnel,
  gradientes, defectos distribuidos, estrechamiento del gap y Fermi-Dirac puestos al azar, ni en 156 con varias cargas y túnel hacia los defectos. Con
  parámetros deliberadamente extremos falló en 0 de 65 con 5 capas, 1 de 24 con 10 y 3 de 12 con 20. El programa avisa.
- **Tiempo:** ningún fallo al apagar la luz en 124 de esos dispositivos con varias cargas, ni en 42 a los que además se les pusieron iones móviles y se les
  midió la curva de ida y vuelta. En 60 se siguió hasta que nada cambiara: la corriente final es la del estado estacionario, con una diferencia relativa menor
  que 2·10⁻⁷.
- **Malla:** en 57 dispositivos al azar, frente a mallas mucho más finas, el 95 % queda dentro de 0.07 mV en Voc,
  0.007 mA/cm² en Jsc y 0.4 % en corriente oscura.
- **Procesador y compilador:** los ocho ejemplos de una dimensión y doce dispositivos al azar, con todas las opciones, se corrieron en el núcleo compilado para Apple Silicon
  y para Intel, y con Clang y GCC. En estado estacionario y con señal alterna los resultados coinciden en diez cifras. En el tiempo, donde el paso se elige sobre
  la marcha, en cuatro, salvo corrientes menores que 10⁻⁹ A/cm².
- **Memoria:** ningún error con los detectores de Clang (AddressSanitizer y UndefinedBehaviorSanitizer).
- **Sistemas:** GitHub instala SIM1D, corre las pruebas y abre la ventana en Linux, Windows y macOS con cada cambio
  ([resultados](https://github.com/togomezz1/SIM1D/actions)).

## 8. Dos dimensiones

`python validation/two_dimensions.py`

- **Igual que en 1D.** Si nada cambia a lo ancho, el cálculo en dos dimensiones debe dar lo mismo que el núcleo 1D. En seis ejemplos y dos pilas de 15 y 30 capas,
  entre 1 mV y 0.6 V, la corriente a oscuras difiere en 7·10⁻¹² o menos, en términos relativos, y la corriente con luz en 2·10⁻¹³ o menos. La eficiencia
  cuántica difiere en 5·10⁻¹⁰ o menos.
- **Casos exactos.** La última columna es para la malla que usa la prueba.

| Ley | Con qué se compara | Mayor diferencia |
|---|---|---|
| Lámina con contactos parciales | Resistencia por transformación conforme, con los contactos en la misma cara o en caras opuestas | 0.22 % |
| Recombinación en un borde de grano | Difusión hacia un plano que recombina, 10³ y 10⁶ cm/s | 0.05 % |
| Recombinación en una cara sin metal | Difusión hacia una superficie, 10³ y 10⁵ cm/s | 0.011 % |
| Borde de grano cargado | Carga y barrera con Poisson-Boltzmann, 10¹¹ y 10¹² cm⁻² | 0.32 % |
| Reciprocidad de Donolato | Dedo, borde de grano cargado y cara que recombina, a la vez | 0.0001 % |

- **Malla.** Al dividir todos los pasos por dos, el error de la lámina baja de 0.52 a 0.22 y a 0.10 %. En una celda de silicio con dedos cada 2 mm, dividir por dos los pasos de
  la profundidad, los de lo ancho o los dos cambia la corriente 0.004 % o menos a 0 y 0.55 V, y 0.12 % a 0.65 V, casi en circuito abierto.
- **Eficiencia cuántica.** Sale de una sola cuenta lineal. Se comparó con agregar de verdad un poco de luz y restar las corrientes, en una celda de CdTe con un
  dedo, un borde de grano cargado y una cara que recombina: la diferencia es menor que 10⁻⁸. En la celda de silicio con dedos, su suma sobre el espectro solar da
  34.688 mA/cm² y la corriente de cortocircuito es 34.682 mA/cm².
- **Corriente a lo largo de una capa.** En esa celda de silicio, el voltaje que se pierde en el emisor es 20.3 mV. La fórmula usual, ρJL²/3, da 20.8 mV: supone que toda la corriente
  viaja por el emisor.
- **Borde de grano publicado.** Es la prueba TEST4 de [Sesame](https://github.com/usnistgov/sesame), que trae la corriente calculada con COMSOL: una unión n-p de 3 x 3 µm con un
  borde de grano cargado. SIM1D difiere 0.3 % entre 0 y 0.6 V, 0.5 % a 0.7 V y 0.7 % a 0.8 V. Sesame se exige 1 %.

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
- Al apagar la luz, tres dispositivos al azar no llegaban hasta el final. Donde los portadores o la ocupación de un defecto caían muy rápido, la fórmula del
  tiempo pedía valores negativos. Y con varias cargas, restar dos ocupaciones casi iguales dejaba ruido cuando ya casi no había electrones.

## Datos y licencias

- `data/hamrouni_2026/`: R. Hamrouni, A. Hamrouni, C. Azzeddine y S. Benramache, Zenodo (2026),
  [10.5281/zenodo.25155359](https://doi.org/10.5281/zenodo.25155359), con licencia CC BY 4.0.
- `data/neukom_2019/`: puntos de las curvas de M. T. Neukom y otros, *ACS Appl. Mater. Interfaces* 11, 23320 (2019),
  [10.1021/acsami.9b04991](https://doi.org/10.1021/acsami.9b04991), con licencia CC BY 4.0.
- `data/commercial/`: pocos puntos de cada curva publicada, con su fuente. Las figuras son de sus autores y no están aquí.
- Los archivos de [Le Corre](https://github.com/VMLC-PV/PVLC) y
  [Patel](https://github.com/sunraj-patel/perovskite-agents) no declaran licencia. Solo se citan; hay que descargarlos
  de su sitio.
- El archivo de referencia de IonMonger está en [su repositorio](https://github.com/PerovskiteSCModelling/IonMonger), en `Code/Tests/Data`. No se incluye
  porque su licencia es otra, AGPL-3.0.
- De los artículos y de la tesis se tomaron valores numéricos, citando la fuente.
