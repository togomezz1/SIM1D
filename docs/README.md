# Documentación de SIM1D

| Archivo | Contenido |
|---|---|
| [SIM1D_documentacion.pdf](SIM1D_documentacion.pdf) | El documento completo |
| [SIM1D_overleaf.zip](SIM1D_overleaf.zip) | La fuente, lista para [abrir en Overleaf](https://www.overleaf.com/docs?snip_uri=https://raw.githubusercontent.com/togomezz1/SIM1D/main/docs/SIM1D_overleaf.zip) o subir con *New Project*, *Upload Project* |
| [latex/](latex) | La misma fuente |
| [documento.py](documento.py) | Compila la fuente y rehace el PDF y el ZIP. Requiere LaTeX |
| [graficas.py](graficas.py) | Hace las gráficas de `latex/figuras/` |
| [graficas_opciones.py](graficas_opciones.py) | Las gráficas de las opciones: túnel, interferencia, capacitancia, iones... Las llama `graficas.py` |
| [graficas_2d.py](graficas_2d.py) | Las de dos dimensiones. También las llama `graficas.py` |
| [estilo.py](estilo.py) | Colores, tamaños y funciones comunes de las gráficas |
| [capturas.py](capturas.py) | Toma las imágenes de la ventana, en `latex/capturas/` |
| [validacion_datos.py](validacion_datos.py) | Repite la comparación con SCAPS-1D y guarda las diferencias en `datos/`. Con `--ionmonger`, también la de los iones móviles |
