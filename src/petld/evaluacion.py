"""
evaluacion.py  -  Comparación final FBP / EMV / U-Net sola / MAP-EM
=====================================================================
Se evalúa sobre el grupo de PRUEBA con TODOS los parámetros ya fijados en validación; este código no
elige ni ajusta nada con prueba (ver README, "Protocolo"). Se puede ejecutar las veces que se quiera:
con la misma GPU y las mismas versiones da los mismos números.

Parámetros fijados (validación):
  - U-Net: mejor.pt (época 78), sin más entrenamiento.
  - MAP-EM: lambda = 1, 100 iteraciones (sin detención temprana).
  - EMV: se reportan (a) 100 iteraciones y (b) la iteración que minimiza el NRMSE medio EN VALIDACIÓN:
         17 (dosis 1/10), 10 (1/50) y 8 (1/100).
  - Dosis 1/10, 1/50, 1/100 de N_FULL = 1e7 cuentas; semilla de ruido propia de prueba (distinta de la de validación).
  - Los cinco métodos se aplican al MISMO sinograma ruidoso de cada corte.
  - Métricas en Bq/mL, dentro de la máscara, data_range = SCALE (máx. de img en entrenamiento).

Uso (desde main.ipynb):
    evaluacion.evaluar('validacion', out_dir, max_pacientes=10)    # ensayo rápido sobre validación
    evaluacion.evaluar('prueba', out_dir)                           # evaluación final (91 pacientes)
"""
import os, time
import numpy as np
import pandas as pd
import torch
from . import config as C
from . import datos as U
from . import ruido_fbp as G
from . import operador as O
from . import recon as R
from .unet import UNet

LAMBDA = 1.0
N_ITER = 100
ITER_EMV_OPT = [17, 10, 8]            # por dosis [1/10, 1/50, 1/100], elegidas en validación
SEED_PRUEBA = C.SEED_PRUEBA
N_BOOT = 10000
N_EJEMPLOS = 4
NOMBRES = ['1/10', '1/50', '1/100']
METODOS = ['FBP', 'EMV 100 it', 'EMV it. óptima (valid.)', 'U-Net sola', 'MAP-EM (λ=1, 100 it)']


def cargar_grupo_final(div, grupo, max_pacientes=None):
    sub = div[div['grupo'] == grupo]
    if max_pacientes:
        sub = sub.iloc[:max_pacientes]
    imgs, sinos, pacs = [], [], []
    for _, f in sub.iterrows():
        d = np.load(U.ruta_npz(f))
        imgs.append(d['img'].astype(np.float32)); sinos.append(d['sino'].astype(np.float32))
        pacs += [f['paciente']] * d['img'].shape[0]
    return np.concatenate(imgs), np.concatenate(sinos), np.array(pacs)


def ic_media(valores, pacs, rng):
    """Media por corte y su IC95 % por bootstrap remuestreando PACIENTES."""
    unicos = np.unique(pacs)
    pp = np.array([valores[pacs == p].mean() for p in unicos])
    medias = pp[rng.integers(0, len(pp), size=(N_BOOT, len(pp)))].mean(1)
    lo, hi = np.percentile(medias, [2.5, 97.5])
    return valores.mean(), valores.std(), lo, hi


@torch.no_grad()
def evaluar(grupo, out_dir, max_pacientes=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    ruta_res = f'{out_dir}/resultados_{grupo}.npz'

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    div = pd.read_csv(U.DIVISION_CSV)
    scale = U.obtener_scale(div)
    imgs, sinos, pacs = cargar_grupo_final(div, grupo, max_pacientes)
    assert not (set(pacs) & set(div[div['grupo'] != grupo]['paciente'])), 'FUGA entre grupos'
    print(f'Grupo "{grupo}": {len(imgs)} cortes de {len(set(pacs))} pacientes x 3 dosis | SCALE = {scale:.1f}')

    datos = G.DatosGPU(imgs, sinos, scale, dev)
    P = O.ProyectorGPU(dev)
    m = P.mask
    ck = torch.load(C.RUTA_PESOS, map_location=dev)
    model = UNet().to(dev); model.load_state_dict(ck['model']); model.eval()
    assert abs(ck['scale'] - scale) < 1e-3
    print(f'U-Net cargada (época {ck["epoca"]}); MAP-EM con lambda = {LAMBDA}, {N_ITER} iteraciones')

    N, niv = datos.n, 3
    ref = datos.imgs * m
    z = lambda *s: np.zeros(s, np.float32)
    fbp_s, fbp_n, un_s, un_n = z(niv, N), z(niv, N), z(niv, N), z(niv, N)
    em_s, em_n, mp_s, mp_n = z(niv, N, N_ITER), z(niv, N, N_ITER), z(niv, N, N_ITER), z(niv, N, N_ITER)
    ej_idx = np.sort(np.random.default_rng(3).choice(N, min(N_EJEMPLOS, N), replace=False))
    ejemplos = z(niv, len(ej_idx), 6, 128, 128)       # ref, FBP, EMV óptima, EMV 100, U-Net, MAP-EM

    def medir(r, xb):
        return R.ssim_mask(r, xb, m, scale).cpu().numpy(), R.nrmse_mask(r, xb, m).cpu().numpy()

    t0 = time.time()
    for n, s0, idx, frac, k, y in R.bloques_ruido_val(datos, semilla=SEED_PRUEBA):
        kk = k[:, None, None]
        sl = slice(s0, s0 + len(idx))
        r = ref[idx]
        # FBP
        xf = datos.fbp(y) / kk * m
        fbp_s[n, sl], fbp_n[n, sl] = medir(r, xf)
        # U-Net sola (prior)
        x0 = datos.fbp(y) / kk * datos.mask / scale
        x1 = ((torch.log10(frac) + 1.5) / 0.5)[:, None, None].expand_as(x0)
        p_bq = model(torch.stack([x0, x1], 1))[:, 0] * datos.mask * scale
        un_s[n, sl], un_n[n, sl] = medir(r, p_bq)
        # EMV
        x_opt = None
        for it, x in enumerate(R.mlem(P, y, N_ITER), start=1):
            xb = x / kk
            em_s[n, sl, it - 1], em_n[n, sl, it - 1] = medir(r, xb)
            if it == ITER_EMV_OPT[n]:
                x_opt = xb.clone()
        x_100 = xb
        # MAP-EM
        p_cuentas = p_bq * kk
        beta = R.beta_desde_lambda(P, p_cuentas, LAMBDA)
        for it, x in enumerate(R.mapem(P, y, p_cuentas, beta, N_ITER), start=1):
            xb = x / kk
            mp_s[n, sl, it - 1], mp_n[n, sl, it - 1] = medir(r, xb)
        x_map = xb
        for q, i in enumerate(ej_idx):
            if s0 <= i < s0 + len(idx):
                j = i - s0
                for c, im in enumerate([r, xf, x_opt, x_100, p_bq, x_map]):
                    ejemplos[n, q, c] = im[j].cpu().numpy()
        print(f'  dosis {NOMBRES[n]}, cortes {s0}-{s0+len(idx)-1}  ({(time.time()-t0)/60:.1f} min)')

    np.savez_compressed(ruta_res, fbp_s=fbp_s, fbp_n=fbp_n, un_s=un_s, un_n=un_n, em_s=em_s, em_n=em_n,
                        mp_s=mp_s, mp_n=mp_n, pacientes=pacs, ejemplos=ejemplos, ej_idx=ej_idx,
                        lam=LAMBDA, iter_emv_opt=np.array(ITER_EMV_OPT), semilla=SEED_PRUEBA,
                        epoca_unet=ck['epoca'])

    # ---- métricas finales por método: [niv, N]
    opt_s = np.stack([em_s[f, :, ITER_EMV_OPT[f] - 1] for f in range(niv)])
    opt_n = np.stack([em_n[f, :, ITER_EMV_OPT[f] - 1] for f in range(niv)])
    fin = {'FBP': (fbp_s, fbp_n), 'EMV 100 it': (em_s[:, :, -1], em_n[:, :, -1]),
           'EMV it. óptima (valid.)': (opt_s, opt_n), 'U-Net sola': (un_s, un_n),
           'MAP-EM (λ=1, 100 it)': (mp_s[:, :, -1], mp_n[:, :, -1])}
    rng = np.random.default_rng(0)
    filas = []
    for f in range(niv):
        for nom in METODOS:
            s, nr = fin[nom]
            ms, ds, ls, hs = ic_media(s[f], pacs, rng)
            mn, dn, ln, hn = ic_media(nr[f], pacs, rng)
            filas.append({'dosis': NOMBRES[f], 'metodo': nom, 'SSIM': ms, 'SSIM_DE_cortes': ds,
                          'SSIM_IC95_bajo': ls, 'SSIM_IC95_alto': hs, 'NRMSE': mn, 'NRMSE_DE_cortes': dn,
                          'NRMSE_IC95_bajo': ln, 'NRMSE_IC95_alto': hn})
    tabla = pd.DataFrame(filas)
    tabla.to_csv(f'{out_dir}/tabla_principal_{grupo}.csv', index=False)

    # ---- comparaciones pareadas (positivo = el primero es mejor)
    pares = [('MAP-EM (λ=1, 100 it)', 'U-Net sola'), ('MAP-EM (λ=1, 100 it)', 'EMV it. óptima (valid.)'),
             ('MAP-EM (λ=1, 100 it)', 'EMV 100 it'), ('MAP-EM (λ=1, 100 it)', 'FBP'),
             ('U-Net sola', 'EMV it. óptima (valid.)')]
    filas = []
    for f in range(niv):
        for a, b in pares:
            dn = fin[b][1][f] - fin[a][1][f]
            ds = fin[a][0][f] - fin[b][0][f]
            mn, _, ln, hn = ic_media(dn, pacs, rng)
            ms, _, ls, hs = ic_media(ds, pacs, rng)
            filas.append({'dosis': NOMBRES[f], 'A (mejor si >0)': a, 'B': b,
                          'NRMSE_mejora': mn, 'NRMSE_IC95_bajo': ln, 'NRMSE_IC95_alto': hn,
                          'NRMSE_mejora_rel_%': 100 * mn / fin[b][1][f].mean(),
                          'NRMSE_%cortes_A_mejor': 100 * (dn > 0).mean(),
                          'SSIM_mejora': ms, 'SSIM_IC95_bajo': ls, 'SSIM_IC95_alto': hs,
                          'IC_NRMSE_excluye_0': bool(ln > 0 or hn < 0)})
    pareada = pd.DataFrame(filas)
    pareada.to_csv(f'{out_dir}/comparaciones_pareadas_{grupo}.csv', index=False)

    pd.set_option('display.width', 250)
    print(f'\n===== RESULTADOS ({grupo}) - media por corte; IC 95 % por bootstrap de pacientes =====')
    for f in range(niv):
        t = tabla[tabla.dosis == NOMBRES[f]]
        print(f'\nDosis {NOMBRES[f]}')
        print(t[['metodo', 'SSIM', 'SSIM_IC95_bajo', 'SSIM_IC95_alto', 'NRMSE', 'NRMSE_IC95_bajo',
                 'NRMSE_IC95_alto']].round(4).to_string(index=False))
    print('\n===== COMPARACIONES PAREADAS (mejora positiva = A mejor que B) =====')
    print(pareada[['dosis', 'A (mejor si >0)', 'B', 'NRMSE_mejora', 'NRMSE_IC95_bajo', 'NRMSE_IC95_alto',
                   'NRMSE_mejora_rel_%', 'NRMSE_%cortes_A_mejor', 'IC_NRMSE_excluye_0']].round(4).to_string(index=False))

    # ---- figura: curvas por iteración
    its = np.arange(1, N_ITER + 1)
    fig, ax = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    for f in range(niv):
        for fila, (emv, mp, fb, un, nom) in enumerate([(em_s, mp_s, fbp_s, un_s, 'SSIM'),
                                                        (em_n, mp_n, fbp_n, un_n, 'NRMSE')]):
            a = ax[fila, f]
            a.plot(its, emv[f].mean(0), 'k--', label='EMV')
            a.plot(its, mp[f].mean(0), label='MAP-EM (λ=1)')
            a.axhline(un[f].mean(), ls=':', c='r', label='U-Net sola')
            a.axhline(fb[f].mean(), ls='-.', c='gray', label='FBP')
            a.axvline(ITER_EMV_OPT[f], ls=':', c='k', alpha=.3)
            a.set_title(f'Dosis {NOMBRES[f]} - {nom}'); a.set_xlabel('iteración'); a.grid(alpha=.3)
            if fila == 1:
                a.set_ylim(0, 1.0 if f else 0.6)
    ax[0, 0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f'{out_dir}/curvas_{grupo}.png', dpi=140); plt.close(fig)

    # ---- figuras de ejemplos (con la imagen low-dose y mapas de error): ver figuras.py
    from . import figuras
    figuras.ejemplos_y_mapas_error(ruta_res, out_dir, grupo)
    print('\nGuardado en', out_dir)
