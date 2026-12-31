#!/bin/sh
# Agrega SIM1D al menú de aplicaciones de Linux, solo para este usuario. Con --quitar lo desinstala.
set -e
aqui="$(cd "$(dirname "$0")" && pwd)"
datos="${XDG_DATA_HOME:-$HOME/.local/share}"
programa="$datos/SIM1D"
menu="$datos/applications/sim1d.desktop"

if [ "$1" = "--quitar" ]; then
    rm -rf "$programa" "$menu"
    echo "SIM1D quedó desinstalado."
    exit
fi
if [ "$aqui" = "$programa" ]; then
    echo "SIM1D ya está instalado. Para quitarlo: sh \"$programa/instalar.sh\" --quitar"
    exit
fi

rm -rf "$programa"
mkdir -p "$programa" "$datos/applications"
cp -R "$aqui/." "$programa"
cat > "$menu" <<FIN
[Desktop Entry]
Type=Application
Name=SIM1D
Comment=Simulador de celdas solares en una dimensión
Exec="$programa/SIM1D"
Icon=$programa/_internal/sim1d/gui/icons/sim1d.svg
Categories=Education;Science;
FIN
echo "SIM1D ya está en el menú de aplicaciones."
