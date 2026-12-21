Crear proyecto en ubicacion raiz
    uv init --no-package 
Ejecutar archivo python
    uv run main.py
Instalar version python
    uv python install 3.14.7
Seleccionar version python 
    uv python pin 3.14.7

Crear script
    uv init --script tuples.py --python 3.12
Agregar paquete a script
    uv add --script tuples.py "rich"
Ejecutar script
    uv run --script tuples.py
