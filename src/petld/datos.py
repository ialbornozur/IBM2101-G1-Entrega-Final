"""
datos.py  -  Pipeline de datos para la U-Net (paso 1: SOLO datos, sin entrenar)
====================================================================================
Arma las parejas (entrada, objetivo) con ruido Poisson al vuelo.

Decisiones del proyecto:
  - Se usa division.csv tal cual (no se vuelve a dividir). Este módulo solo carga
    'entrenamiento' y 'validacion'. El grupo 'prueba' NO se carga nunca.
  - Dosis: fracción aleatoria log-uniforme en [1/100, 1/10] de N_FULL = 1e7 cuentas.
      k = (N_FULL * fraccion) / sino.sum();   y = Poisson(sino * k)
  - Entrada: 2 canales
        canal 0: FBP rampa de y, dividido por k (Bq/mL) y por SCALE, x máscara
        canal 1: constante con la dosis, log10(fraccion) llevado a [-1, 1]
  - Objetivo: img / SCALE, x máscara.   (SCALE fijo, nunca el máximo de cada imagen)
  - Entrenamiento: ruido NUEVO en cada llamada (cada época es una realización distinta).
  - Validación: ruido FIJO (semilla determinista) en los 3 niveles 1/10, 1/50, 1/100,
    para que las curvas de validación sean comparables entre épocas.
  - También se devuelve k, para pasar el prior a escala de cuentas en MAP-EM (p * SCALE * k).

Uso (Colab):
    !python unet_datos.py          # verificación: estadísticas, tiempos e imagen de control
"""
import os, json, time
import numpy as np
import pandas as pd
from skimage.transform import iradon

# ----------------------------- CONFIGURACIÓN -----------------------------
from . import config as C
DATA_DIR = C.DATA_DIR
DIVISION_CSV = C.DIVISION_CSV
OUT_DIR = f'{C.RESULTS_DIR}/verificacion'
DATA_RANGE_JSON = C.DATA_RANGE_JSON               # SCALE guardado en assets/ (no hace falta el entrenamiento)

N_FULL = C.N_FULL
LOG10_FRAC_MIN, LOG10_FRAC_MAX = -2.0, -1.0       # 1/100 .. 1/10
NIVELES_VAL = C.NIVELES_DOSIS
SEED_VAL = C.SEED_VAL                             # ruido fijo de validación
THETA = np.arange(180, dtype=float)

# ------------------------------ UTILIDADES -------------------------------
def ruta_npz(fila):
    nombre = str(fila['paciente'])
    if not nombre.endswith('.npz'):
        nombre += '.npz'
    return os.path.join(DATA_DIR, fila['parte'], nombre)

_MASK = None
def mascara():
    """Píxeles que el proyector cubre: A^T 1 > 0 (misma máscara que la línea base)."""
    global _MASK
    if _MASK is None:
        _MASK = iradon(np.ones((128, 180)), theta=THETA, circle=True, filter_name=None) > 0
    return _MASK

def obtener_scale(div=None):
    """Constante fija de normalización = máx. de img en ENTRENAMIENTO (data_range de la línea base)."""
    if os.path.exists(DATA_RANGE_JSON):
        return float(json.load(open(DATA_RANGE_JSON))['data_range'])
    if os.path.exists(C.RUTA_PESOS):                     # los pesos entregados guardan el SCALE con el que se entrenaron
        import torch
        return float(torch.load(C.RUTA_PESOS, map_location='cpu')['scale'])
    mx = 0.0
    for _, f in div[div['grupo'] == 'entrenamiento'].iterrows():
        mx = max(mx, float(np.load(ruta_npz(f))['img'].max()))
    return mx

def codificar_dosis(frac):
    """log10(frac) in [-2,-1]  ->  [-1, 1]"""
    return (np.log10(frac) + 1.5) / 0.5

def cargar_grupo(div, grupo, max_pacientes=None):
    """Carga img y sino de un grupo EN MEMORIA. Solo acepta entrenamiento/validacion."""
    assert grupo in ('entrenamiento', 'validacion'), 'este módulo nunca carga el grupo prueba'
    sub = div[div['grupo'] == grupo]
    if max_pacientes:
        sub = sub.iloc[:max_pacientes]
    imgs, sinos, pacs = [], [], []
    for _, f in sub.iterrows():
        d = np.load(ruta_npz(f))
        imgs.append(d['img'].astype(np.float32)); sinos.append(d['sino'].astype(np.float32))
        pacs += [f['paciente']] * d['img'].shape[0]
    return np.concatenate(imgs), np.concatenate(sinos), np.array(pacs)

# ------------------------- DESCARGA DE LOS DATOS -------------------------
def _sha256(ruta, bloque=1 << 20):
    import hashlib
    h = hashlib.sha256()
    with open(ruta, 'rb') as f:
        for b in iter(lambda: f.read(bloque), b''):
            h.update(b)
    return h.hexdigest()


def asegurar_datos(grupos=('validacion', 'prueba')):
    """Se asegura de que los .npz de cada grupo estén en DATA_DIR; si faltan, descarga el zip del grupo desde
    C.DATOS_URL_BASE, verifica tamaño y sha256 (assets/datos_manifest.json) y lo descomprime.
    No requiere Drive ni credenciales: la fuente debe ser una URL pública fija (ver README)."""
    import urllib.request, zipfile
    div = pd.read_csv(DIVISION_CSV)
    for g in grupos:
        sub = div[div['grupo'] == g]
        if all(os.path.exists(ruta_npz(f)) for _, f in sub.iterrows()):
            print(f'Datos "{g}": ya están ({len(sub)} pacientes)')
            continue
        man = json.load(open(C.DATOS_MANIFEST))[g]
        os.makedirs(DATA_DIR, exist_ok=True)
        zpath = os.path.join(DATA_DIR, man['archivo'])
        print(f'Descargando {man["archivo"]} ({man["bytes"]/1e6:.0f} MB)...')
        if C.DATOS_URL_BASE is not None:                     # URL pública directa (GitHub release, Zenodo, etc.)
            urllib.request.urlretrieve(f'{C.DATOS_URL_BASE}/{man["archivo"]}', zpath)
        elif man.get('gdrive_id'):                           # archivo de Drive compartido "con el enlace" (sin montar Drive)
            import gdown                                      # viene preinstalado en Colab
            gdown.download(id=man['gdrive_id'], output=zpath, quiet=False)
        else:
            raise RuntimeError(f'Faltan los datos del grupo "{g}" y no hay fuente definida: completar '
                               'config.DATOS_URL_BASE o "gdrive_id" en assets/datos_manifest.json (ver README, "Datos").')
        assert os.path.getsize(zpath) == man['bytes'], f'tamaño distinto al esperado en {man["archivo"]}'
        assert _sha256(zpath) == man['sha256'], f'sha256 distinto al esperado en {man["archivo"]} (archivo corrupto)'
        with zipfile.ZipFile(zpath) as z:
            z.extractall(DATA_DIR)
        os.remove(zpath)
        assert all(os.path.exists(ruta_npz(f)) for _, f in sub.iterrows()), 'faltan pacientes tras descomprimir'
        print(f'Datos "{g}": listos ({len(sub)} pacientes)')


def fabricar_ejemplo(img, sino, frac, rng, scale):
    """Un corte -> (entrada[2,128,128], objetivo[1,128,128], mascara[1,128,128], k)."""
    m = mascara()
    k = (N_FULL * frac) / float(sino.sum())
    y = rng.poisson(sino.astype(np.float64) * k).astype(np.float64)
    fbp = iradon(y, theta=THETA, circle=True, filter_name='ramp') / k          # Bq/mL
    x0 = (fbp * m / scale).astype(np.float32)
    x1 = np.full_like(x0, codificar_dosis(frac))
    objetivo = (img * m / scale).astype(np.float32)
    return (np.stack([x0, x1]), objetivo[None], m[None].astype(np.float32), np.float32(k))

# ------------------------------- DATASETS --------------------------------
def crear_datasets(div, scale, max_pacientes=None):
    import torch
    from torch.utils.data import Dataset

    class DatasetTrain(Dataset):
        """Ruido y dosis nuevos en cada acceso."""
        def __init__(self, imgs, sinos):
            self.imgs, self.sinos = imgs, sinos
        def __len__(self):
            return len(self.imgs)
        def __getitem__(self, i):
            rng = np.random.default_rng()                       # entropía del SO: siempre distinto
            frac = 10 ** rng.uniform(LOG10_FRAC_MIN, LOG10_FRAC_MAX)
            x, t, m, k = fabricar_ejemplo(self.imgs[i], self.sinos[i], frac, rng, scale)
            return (torch.from_numpy(x), torch.from_numpy(t), torch.from_numpy(m),
                    torch.tensor(k), torch.tensor(frac, dtype=torch.float32))

    class DatasetVal(Dataset):
        """Cada corte en los 3 niveles de dosis, con ruido fijo (reproducible)."""
        def __init__(self, imgs, sinos):
            self.imgs, self.sinos = imgs, sinos
        def __len__(self):
            return len(self.imgs) * len(NIVELES_VAL)
        def __getitem__(self, j):
            i, n = divmod(j, len(NIVELES_VAL))
            rng = np.random.default_rng(np.random.SeedSequence([SEED_VAL, i, n]))
            frac = NIVELES_VAL[n]
            x, t, m, k = fabricar_ejemplo(self.imgs[i], self.sinos[i], frac, rng, scale)
            return (torch.from_numpy(x), torch.from_numpy(t), torch.from_numpy(m),
                    torch.tensor(k), torch.tensor(frac, dtype=torch.float32))

    itr, str_, ptr = cargar_grupo(div, 'entrenamiento', max_pacientes)
    iva, sva, pva = cargar_grupo(div, 'validacion', max_pacientes)
    assert not (set(ptr) & set(pva)), 'FUGA: hay pacientes en entrenamiento y validación'
    return DatasetTrain(itr, str_), DatasetVal(iva, sva), ptr, pva

# ------------------------------ VERIFICACIÓN -----------------------------
def verificar(max_pacientes=None, n_lote=16, n_lotes_tiempo=15):
    import torch
    from torch.utils.data import DataLoader
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    os.makedirs(OUT_DIR, exist_ok=True)
    div = pd.read_csv(DIVISION_CSV)
    scale = obtener_scale(div)
    print(f'SCALE fijo = {scale:.1f} Bq/mL')

    t0 = time.time()
    ds_tr, ds_va, ptr, pva = crear_datasets(div, scale, max_pacientes)
    print(f'Carga en memoria: {time.time()-t0:.0f} s | entrenamiento: {len(ds_tr)} cortes '
          f'({len(set(ptr))} pacientes) | validación: {len(ds_va)//3} cortes '
          f'({len(set(pva))} pacientes) x 3 dosis = {len(ds_va)} muestras')
    print('Pacientes compartidos entrenamiento/validación:', len(set(ptr) & set(pva)))

    # estadísticas de entrada/objetivo por dosis (validación, ruido fijo)
    print('\nEstadísticas dentro de la máscara (valores normalizados por SCALE):')
    m = mascara()
    for n, nom in enumerate(['1/10', '1/50', '1/100']):
        xs, ts = [], []
        for i in range(0, len(ds_va) // 3, max(1, len(ds_va) // 3 // 40)):
            x, t, _, _, _ = ds_va[i * 3 + n]
            xs.append(x[0].numpy()[m]); ts.append(t[0].numpy()[m])
        xs, ts = np.concatenate(xs), np.concatenate(ts)
        print(f'  dosis {nom}: entrada p0.1/p50/p99.9 = {np.percentile(xs,0.1):.2f} / '
              f'{np.percentile(xs,50):.2f} / {np.percentile(xs,99.9):.2f} | '
              f'objetivo máx = {ts.max():.2f}, media = {ts.mean():.3f}')

    # tiempo de lectura por lote con workers
    dl = DataLoader(ds_tr, batch_size=n_lote, shuffle=True, num_workers=os.cpu_count() or 1,
                    drop_last=True)
    t0 = time.time(); n = 0
    for b, lote in enumerate(dl):
        n += 1
        if b == 0:
            t0 = time.time()
        if b >= n_lotes_tiempo:
            break
    seg = (time.time() - t0) / max(1, n - 1)
    print(f'\nForma del lote: entrada {tuple(lote[0].shape)}, objetivo {tuple(lote[1].shape)}')
    print(f'~{seg:.2f} s por lote de {n_lote} -> ~{seg * len(ds_tr) / n_lote / 60:.1f} min por época '
          f'(solo datos, {dl.num_workers} workers)')

    # que el ruido de entrenamiento sea realmente distinto cada vez
    a, b2 = ds_tr[0][0][0], ds_tr[0][0][0]
    print('Dos accesos al mismo corte de entrenamiento son iguales:', bool(torch.equal(a, b2)),
          '(debe ser False)')
    v1, v2 = ds_va[0][0], ds_va[0][0]
    print('Dos accesos al mismo corte de validación son iguales:', bool(torch.equal(v1, v2)),
          '(debe ser True)')

    # imagen de control: 4 cortes de entrenamiento
    rng = np.random.default_rng(7)
    idx = rng.choice(len(ds_tr), size=4, replace=False)
    fig, ax = plt.subplots(4, 4, figsize=(9, 9))
    for r, i in enumerate(idx):
        _, t, _, _, _ = ds_tr[i]
        ax[r, 0].imshow(t[0], cmap='gray', vmin=0, vmax=1); ax[r, 0].set_title('objetivo' if r == 0 else '')
        for c, frac in enumerate(NIVELES_VAL, start=1):
            x, *_ = fabricar_ejemplo(ds_tr.imgs[i], ds_tr.sinos[i], frac, np.random.default_rng(), scale)
            ax[r, c].imshow(x[0], cmap='gray', vmin=0, vmax=1)
            if r == 0:
                ax[r, c].set_title(f'entrada {["1/10","1/50","1/100"][c-1]}')
        for a_ in ax[r]:
            a_.axis('off')
    plt.tight_layout()
    ruta = os.path.join(OUT_DIR, 'control_datos.png')
    plt.savefig(ruta, dpi=120); plt.close(fig)
    print('Imagen de control guardada en', ruta)

if __name__ == '__main__':
    verificar()
