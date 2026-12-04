"""
crear_zips_por_grupo.py  -  Empaqueta los .npz por grupo (entrenamiento / validacion / prueba) para publicarlos
===============================================================================================================
Lo corre UNA vez quien tiene acceso a los datos completos (no se ejecuta en main.ipynb).

Entrada : carpeta con PART1/, PART2/, PART3/ (los .npz de sinograma_cerebro.py) y division.csv
Salida  : datos_<grupo>.zip  (con la estructura PARTn/<paciente>.npz)  y  assets/datos_manifest.json
          con el tamaño y el sha256 de cada zip (lo usa datos.asegurar_datos para verificar la descarga).

Uso:
    python preprocesamiento/crear_zips_por_grupo.py  RUTA_A_LOS_DATOS  RUTA_DE_SALIDA
"""
import sys, os, json, zipfile, hashlib
import pandas as pd

datos, salida = sys.argv[1], sys.argv[2]
raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
div = pd.read_csv(os.path.join(raiz, 'division.csv'))
os.makedirs(salida, exist_ok=True)
manifiesto = {}
for g in ['entrenamiento', 'validacion', 'prueba']:
    ruta = os.path.join(salida, f'datos_{g}.zip')
    with zipfile.ZipFile(ruta, 'w', zipfile.ZIP_STORED) as z:     # .npz ya vienen comprimidos
        for _, f in div[div['grupo'] == g].iterrows():
            nombre = str(f['paciente']); nombre += '' if nombre.endswith('.npz') else '.npz'
            z.write(os.path.join(datos, f['parte'], nombre), arcname=f'{f["parte"]}/{nombre}')
    h = hashlib.sha256()
    with open(ruta, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    manifiesto[g] = {'archivo': os.path.basename(ruta), 'bytes': os.path.getsize(ruta), 'sha256': h.hexdigest()}
    print(g, manifiesto[g])
os.makedirs(os.path.join(raiz, 'assets'), exist_ok=True)
json.dump(manifiesto, open(os.path.join(raiz, 'assets', 'datos_manifest.json'), 'w'), indent=2)
print('Escrito assets/datos_manifest.json (súbelo al repositorio); sube los zips donde acordaste (ver README).')
