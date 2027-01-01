<h1 align="center">SIM1D</h1>

<p align="center">
<b>Simulador de celdas solares en una y dos dimensiones</b><br>
Describa una celda capa por capa y obtenga su curva J-V, su eficiencia y lo que ocurre adentro.
</p>

<p align="center">
<a href="docs/SIM1D_documentacion.pdf"><b>Documentación (PDF)</b></a> ·
<a href="#instalar">Instalar</a> ·
<a href="#usar">Usar</a> ·
<a href="#validación">Validación</a> ·
<a href="#citar">Citar</a>
</p>

<p align="center">
<a href="https://github.com/togomezz1/SIM1D/actions/workflows/pruebas.yml"><img src="https://github.com/togomezz1/SIM1D/actions/workflows/pruebas.yml/badge.svg" alt="Pruebas automáticas"></a>
</p>

![Ventana de SIM1D con una celda de perovskita](docs/latex/capturas/ventana_bandas.png)

SIM1D resuelve la ecuación de Poisson y las de continuidad de electrones y huecos en una pila de semiconductores, con
el mismo enfoque de SCAPS-1D. Es libre, funciona en Windows, Linux y macOS, y se puede leer y modificar. El cálculo está en C++17,
sin dependencias; la interfaz y las gráficas, en Python.

**Calcula**

- la curva J-V con luz y a oscuras, con Voc, Jsc, factor de forma y eficiencia;
- la eficiencia cuántica externa (EQE) y a dónde va cada fotón;
- a cada voltaje, el diagrama de bandas, los portadores, el campo, las corrientes, la generación y la recombinación;
- la capacitancia según el voltaje y la frecuencia (C-V y C-f);
- la curva J-V de ida y vuelta, con su histéresis, y lo que pasa al apagar la luz.

**Incluye** recombinación por defectos (con su carga), radiativa y Auger; heterouniones con emisión termoiónica; defectos de interfaz;
contactos de banda plana o con barrera; y el espectro AM1.5G de la norma ASTM G173.

**Opciones**, apagadas al empezar:

| Opción | Para qué |
|---|---|
| Resistencias en serie y en paralelo | Rejilla, vidrio conductor y cortocircuitos |
| Defectos distribuidos en energía | Colas de banda y distribuciones uniformes o gaussianas |
| Defectos con varias cargas | Anfóteros, dobles donores y dobles aceptores |
| Composición gradual | Un gap que cambia con la profundidad, como en el CIGS |
| Túnel | Picos delgados en una interfaz, contactos muy dopados y uniones túnel para celdas tándem |
| Túnel hacia los defectos | Fugas donde el campo eléctrico es grande |
| Interferencia óptica | Vidrio, antirreflejo y metal, con 18 materiales medidos |
| Estadística de Fermi-Dirac | Capas muy dopadas |
| Gap según la temperatura y el dopaje | Varshni y estrechamiento del gap |
| Iones móviles | Histéresis de las perovskitas |

*In English: SIM1D is an open-source 1D solar cell simulator (drift-diffusion, similar in scope to SCAPS-1D) with a C++ core and a Python GUI.
The interface and the documentation are in Spanish.*

## Instalar

| Sistema | Descarga |
|---|---|
| Windows 10 y 11 | [**SIM1D-Windows.exe**](https://github.com/togomezz1/SIM1D/releases/latest/download/SIM1D-Windows.exe) |
| macOS 15 o superior, Apple Silicon (M1 en adelante) | [**SIM1D-macOS-AppleSilicon.dmg**](https://github.com/togomezz1/SIM1D/releases/latest/download/SIM1D-macOS-AppleSilicon.dmg) |
| macOS 15 o superior, Intel | [**SIM1D-macOS-Intel.dmg**](https://github.com/togomezz1/SIM1D/releases/latest/download/SIM1D-macOS-Intel.dmg) |
| Linux, procesador Intel o AMD | [**SIM1D-Linux.tar.xz**](https://github.com/togomezz1/SIM1D/releases/latest/download/SIM1D-Linux.tar.xz) |

No hay que instalar nada más: Python y las bibliotecas van adentro.

La primera vez, Windows y macOS muestran un aviso, porque SIM1D no tiene la firma digital, que es paga, con la que Microsoft y Apple reconocen a quien
hizo un programa. Por eso, descárguelo solo de estos enlaces.

- **Windows:** abra el instalador. En el aviso, pulse *Más información* y luego *Ejecutar de todas formas*
  ([qué significa](https://learn.microsoft.com/es-es/windows/apps/package-and-deploy/smartscreen-reputation)). SIM1D queda en el menú Inicio.
- **macOS:** abra el `.dmg` y arrastre SIM1D a *Aplicaciones*. Ábralo, cierre el aviso y, en *Configuración del Sistema → Privacidad y seguridad*, pulse
  *Abrir de todos modos* ([instrucciones de Apple](https://support.apple.com/es-lamr/guide/mac-help/mh40616/mac)).
- **Linux:** en una terminal, en la carpeta donde quedó el archivo, ejecute estas dos líneas. SIM1D queda en el menú de aplicaciones.

```bash
tar xf SIM1D-Linux.tar.xz
sh SIM1D/instalar.sh
```

### Con Python

Hace falta para usar SIM1D en sus propios programas, para modificarlo y en los sistemas que no están en la tabla. Se necesitan Python 3.10 o superior y
un compilador de C++, que se usa una sola vez.

**Windows.** Instale el *Python install manager* de [python.org/downloads](https://www.python.org/downloads/) y las
[Build Tools de Visual Studio](https://visualstudio.microsoft.com/visual-cpp-build-tools/), con la opción *Desarrollo para el escritorio con C++*.
Luego, en PowerShell, línea por línea:

```powershell
py -m venv sim1d-env
.\sim1d-env\Scripts\python -m pip install https://github.com/togomezz1/SIM1D/archive/main.zip
.\sim1d-env\Scripts\sim1d
```

**Linux.** En Ubuntu y Debian (en Fedora, la primera línea es `sudo dnf install python3-devel gcc-c++ xcb-util-cursor`):

```bash
sudo apt install python3-venv python3-dev g++ libxcb-cursor0
python3 -m venv ~/sim1d-env
~/sim1d-env/bin/pip install https://github.com/togomezz1/SIM1D/archive/main.zip
~/sim1d-env/bin/sim1d
```

**macOS.** Instale Python desde [python.org/downloads](https://www.python.org/downloads/) (el que trae macOS es muy viejo) y luego:

```bash
xcode-select --install
python3 -m venv ~/sim1d-env
~/sim1d-env/bin/pip install https://github.com/togomezz1/SIM1D/archive/main.zip
~/sim1d-env/bin/sim1d
```

La última línea abre la ventana y es la única que hace falta de ahí en adelante.

La sección 2 de la [documentación](docs/SIM1D_documentacion.pdf) explica cómo actualizar, cómo desinstalar y qué hacer si algo falla.

> GitHub instala y prueba SIM1D en Windows, Linux y macOS: el código con cada cambio y los instaladores antes de publicarlos.
> [Ver los resultados](https://github.com/togomezz1/SIM1D/actions).

## Usar

La ventana abre con una celda de silicio cargada: pulse **Simular** y debe obtener 19.86 % de eficiencia. En **Ejemplos** hay otros siete
dispositivos: CdS/CdTe, CIGS gradual, perovskita, perovskita con iones móviles, un tándem de perovskita y silicio, un diodo Schottky y una unión p-n.
Y dos en dos dimensiones: silicio con dedos metálicos y CdTe con un borde de grano.

También se puede usar [desde Python](#con-python), por ejemplo para barrer un parámetro:

```python
from sim1d import load_example, run

celda, condiciones = load_example("perovskita_nip")
for espesor in (0.2, 0.4, 0.6, 0.8):
    celda.layers[1].thickness_um = espesor
    m = run(celda, condiciones).metrics
    print(f"{espesor} µm: {m.Voc:.3f} V, {m.Jsc:.2f} mA/cm2, eficiencia {m.eta:.2f} %")
```

### En dos dimensiones (en desarrollo)

También se puede resolver la profundidad junto con una dirección lateral. Sirve para lo que no cabe en una dimensión: contactos que cubren solo una parte
de la cara, bordes de grano y corriente a lo largo de las capas.

En la ventana, elija la dirección lateral debajo de las capas y marque **Simular en dos dimensiones**. Los resultados traen además la pestaña **Mapa**, con
las líneas de corriente. Las pestañas de bandas, portadores, campo, corrientes y recombinación muestran un corte por donde usted elija.

Desde Python, basta con agregarle `lateral` a un dispositivo:

```python
from sim1d import Lateral, Span, Surface, load_example, run

celda, condiciones = load_example("silicio_homounion")
# Media rejilla: 50 µm de metal en 1000 µm de ancho. Los dos lados son espejos. Donde no hay metal, la cara recombina.
celda.lateral = Lateral(width_um=1000, left=[Span(0, 50)], left_surface=Surface(Sn=1e4, Sp=1e4))
m = run(celda, condiciones).metrics
print(f"{m.Voc:.3f} V, {m.Jsc:.2f} mA/cm2, eficiencia {m.eta:.2f} %")  # 0.651 V, 34.68 mA/cm2, eficiencia 18.18 %
```

Un borde de grano se agrega con `grains=[Grain(at_um=..., from_um=..., to_um=..., defects=[...])]`. Este ejemplo calcula 76 voltajes a
oscuras y 76 con luz en 13 790 puntos, y tarda unos 50 s en un Apple M2. El que trae la ventana solo hace la curva con luz, con 15 voltajes, y tarda unos 10.

Todavía no están en dos dimensiones el túnel, los iones móviles, las curvas C-V y C-f ni los cálculos en el tiempo. Si un dispositivo pide algo de esto,
SIM1D lo avisa. La sección 11 de la [documentación](docs/SIM1D_documentacion.pdf) explica las ecuaciones, el método, dos ejemplos y su validación.

## Validación

SIM1D se comparó con 99 casos de solución exacta, con una segunda solución independiente de las mismas ecuaciones y con diez artículos. También con otros
programas libres: [Sesame](https://github.com/usnistgov/sesame) (NIST), [IonMonger](https://github.com/PerovskiteSCModelling/IonMonger) para los iones
móviles y [tmm](https://pypi.org/project/tmm/) para la interferencia. Y con 226 resultados de SCAPS-1D, con las celdas leídas de sus archivos originales:

| Mayor diferencia con SCAPS-1D | Voc | Jsc | FF |
|---|---|---|---|
| Tal como se instala | 1.3 mV | 1.4 % | 0.2 puntos |
| Con el kT y el espectro solar de SCAPS | 0.4 mV | 0.2 % | 0.2 puntos |

SCAPS usa kT = 0.0259 eV a 300 K (el valor correcto es 0.02585) y un espectro más viejo. SIM1D no los copia, y por eso su Voc sale cerca de 1 mV más
alto y su corriente puede diferir hasta 3 % según el gap.

![Curvas J-V y EQE de SCAPS-1D (puntos) y de SIM1D (líneas) en cuatro celdas](validation/scaps_vs_sim1d.png)

Lo que SCAPS no calcula, o no publica con ejemplos, se comparó con resultados publicados de cinco programas comerciales:

| Opción | Programa | Mayor diferencia |
|---|---|---|
| Fermi-Dirac, en una celda de silicio | COMSOL | 0.05 mV en Voc y 0.06 mA/cm² |
| Fermi-Dirac, en una barrera Schottky | nextnano³ | 0.09 % |
| Interferencia, en capas antirreflejo | COMSOL | 0.0002 puntos |
| Túnel en una barrera, a 300 K | COMSOL | 1 % entre -0.6 y 0.15 V; 5 % en todo el rango |
| Túnel hacia los defectos, a 300 K | Lumerical | 9 % |
| Iones, capacitancia y tiempo, en una perovskita | Setfos | 2.8 % en la C-f a oscuras; hasta 22 % en un salto de voltaje |

Con el túnel, casi toda la diferencia viene de que cada programa usa otra fórmula. El quinto es Sentaurus: en una celda de CdS/CdTe da lo mismo que SIM1D
dentro de 0.002 mA/cm².

El detalle, incluido lo que no coincide, está en [validation/README.md](validation/README.md) y en la sección 10 de la documentación.

## Lo que no incluye

Tres dimensiones, superficies texturizadas, movilidades que cambien con el dopaje, ni defectos metaestables. La sección 12 de la documentación
da la lista completa, qué implica cada ausencia y qué hacer mientras tanto.

No hay un número máximo de capas. Una simulación completa tarda cerca de 1 s con 7 capas y de 7 a 10 s con 100 (medido en un Mac con Apple Silicon).

## Documentación

[**SIM1D_documentacion.pdf**](docs/SIM1D_documentacion.pdf) reúne la instalación, el manual, la teoría física, los métodos numéricos, la explicación del
código, diecisiete ejemplos de aplicación y la validación con sus referencias. Está escrita en LaTeX: la fuente está en [docs/latex](docs/latex), y
se puede [abrir en Overleaf](https://www.overleaf.com/docs?snip_uri=https://raw.githubusercontent.com/togomezz1/SIM1D/main/docs/SIM1D_overleaf.zip)
(pide iniciar sesión).

## Organización

| Carpeta | Contenido |
|---|---|
| [`cpp/`](cpp) | Núcleo de cálculo en C++ y su conexión con Python |
| [`src/sim1d/`](src/sim1d) | Paquete de Python: dispositivo, óptica, barridos, ejemplos e interfaz (`gui/`) |
| [`tests/`](tests) | 351 pruebas automáticas |
| [`validation/`](validation) | Comparaciones con fórmulas, SCAPS-1D y otros programas, con sus datos |
| [`docs/`](docs) | Documentación, su fuente y los programas que hacen las gráficas |
| [`instaladores/`](instaladores) | Cómo se arma el programa para Windows, Linux y macOS |

Para modificar el programa:

```bash
git clone https://github.com/togomezz1/SIM1D
cd SIM1D
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
```

Los cambios en Python valen de inmediato; si cambia el C++, repita la instalación. La sección 8.5 de la documentación muestra cómo agregar un mecanismo
físico. Los errores y las propuestas se reciben en [Issues](https://github.com/togomezz1/SIM1D/issues).

## Citar

> T. Gómez Zuleta, *SIM1D: simulador de celdas solares en una dimensión*, versión 0.2.0, 2026. https://github.com/togomezz1/SIM1D

GitHub da la cita en otros formatos con el botón *Cite this repository*. SIM1D forma parte del trabajo de grado en Física de Tomás Gómez Zuleta en la
Universidad de Antioquia.

## Licencia y datos

El programa tiene licencia [MIT](LICENSE). Los datos de `validation/data/hamrouni_2026/` son de R. Hamrouni y otros, con licencia CC BY 4.0 y su
[propia atribución](validation/data/hamrouni_2026/ATTRIBUTION.md); los de `validation/data/neukom_2019/`, de M. T. Neukom y otros, con la misma licencia y
[la suya](validation/data/neukom_2019/ATTRIBUTION.md). El espectro solar viene de la norma ASTM G173 (SMARTS, NREL) y la absorción del silicio, de Green y
Keevers, *Prog. Photovolt.* 3, 189 (1995). Los índices de refracción son de [refractiveindex.info](https://refractiveindex.info), de dominio público (CC0); cada archivo de
`src/sim1d/data/nk/` cita su medición. Las demás fuentes están en la documentación.
