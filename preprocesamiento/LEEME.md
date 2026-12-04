# Preprocesamiento (no se ejecuta en main.ipynb)

Código que generó los datos a partir de UDPET, para documentar su origen:

- `sinograma_cerebro.py`: extrae 10 cortes de cerebro por paciente y calcula su sinograma (`radon`, 180 ángulos, `circle=True`). *(copiar aquí el archivo original)*
- `dividir_dataset.py`: partición por paciente en entrenamiento / validación / prueba (`division.csv`). *(copiar aquí el archivo original)*
- `crear_zips_por_grupo.py`: empaqueta los `.npz` por grupo para publicarlos y genera `assets/datos_manifest.json` (tamaños y sha256).
