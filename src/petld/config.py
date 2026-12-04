"""
config.py  -  Rutas y constantes del proyecto (un solo lugar; nada depende de Drive ni de carpetas personales)
==========================================================================================================
Todas las rutas son relativas a la raíz del repositorio, de modo que funcionan igual en Colab
(/content/<repo>) y en un computador local.

Carpetas:
  data/      datos preprocesados (.npz por paciente, en PART1/2/3).  NO está en el repositorio: se obtienen
             con datos.asegurar_datos() desde la fuente indicada en DATOS_URL_BASE (ver README).
  assets/    archivos pequeños que SÍ están en el repositorio: pesos entrenados, historial, A, SCALE.
  results/   todo lo que genera main.ipynb (figuras y tablas).
"""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]

DATA_DIR = str(RAIZ / 'data')
ASSETS_DIR = str(RAIZ / 'assets')
RESULTS_DIR = str(RAIZ / 'results')

DIVISION_CSV = str(RAIZ / 'division.csv')                          # partición por paciente (solo se lee)
RUTA_A = f'{ASSETS_DIR}/A_sparse.npz'                              # matriz del sistema (se reconstruye si falta)
RUTA_PESOS = f'{ASSETS_DIR}/mejor.pt'                              # pesos de la U-Net que dieron los resultados
RUTA_HISTORIAL = f'{ASSETS_DIR}/historial_entrenamiento.csv'       # pérdida y NRMSE por época
DATA_RANGE_JSON = f'{ASSETS_DIR}/data_range.json'                  # SCALE = máx. de img en entrenamiento

# ---- datos: fuente de descarga (a completar con lo acordado con el equipo docente) ----
# El notebook descarga  <DATOS_URL_BASE>/<archivo>  para cada grupo que necesite y verifica su sha256
# contra assets/datos_manifest.json (lo genera preprocesamiento/crear_zips_por_grupo.py).
DATOS_URL_BASE = None          # p. ej. 'https://github.com/USUARIO/REPO/releases/download/entrega-final'
DATOS_MANIFEST = f'{ASSETS_DIR}/datos_manifest.json'

# ---- constantes del experimento ----
N_FULL = 1e7                   # cuentas por corte a dosis completa (supuesto del proyecto)
RHO = 1e-6                     # estabilizador numérico de Poisson (no es un fondo físico)
NIVELES_DOSIS = [1/10, 1/50, 1/100]
NOMBRES_DOSIS = ['1/10', '1/50', '1/100']
SEED_VAL = 2024                # ruido fijo de validación
SEED_PRUEBA = 777              # ruido fijo de prueba
SEED_ENTRENAMIENTO = 0
