"""
barrido_lambda.py  -  Ajuste de lambda del MAP-EM en VALIDACIÓN (109 pacientes, 3 dosis)
==========================================================================================
Para cada corte y dosis (los MISMOS sinogramas ruidosos que vio la U-Net y que usó el EMV):
  1. La U-Net (mejor.pt) predice el prior:  p_cuentas = salida * SCALE * k
  2. Se corre MAP-EM (100 iteraciones) para una grilla de lambda, y ML-EM como referencia (lambda = 0).
  3. En cada iteración se mide SSIM y NRMSE en Bq/mL (misma máscara y data_range de siempre).

beta = lambda * s_medio / p_medio.  lambda es la razón entre el peso del prior y el de los datos en un
píxel típico (no depende de la dosis): lambda pequeño -> manda la verosimilitud (como ML-EM);
lambda grande -> el resultado se acerca al prior p.

Qué buscamos: ¿hay un lambda para el que MAP-EM supere a la U-Net sola, y que NO se degrade al seguir
iterando (sin semiconvergencia)?

Uso: desde main.ipynb:  barrido_lambda.correr()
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

LAMBDAS = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
N_ITER = 100


@torch.no_grad()
def correr(max_pacientes=None, lambdas=LAMBDAS, n_iter=N_ITER):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    out_dir = f'{C.RESULTS_DIR}/validacion'
    os.makedirs(out_dir, exist_ok=True)
    dev, scale, datos, pacs = R.cargar_validacion(max_pacientes)
    P = O.ProyectorGPU(dev)
    m = P.mask
    ck = torch.load(C.RUTA_PESOS, map_location=dev)
    model = UNet().to(dev)
    model.load_state_dict(ck['model']); model.eval()
    assert abs(ck['scale'] - scale) < 1e-3, 'SCALE del modelo distinto al de los datos'
    print(f'U-Net cargada (época {ck["epoca"]}). Validación: {datos.n} cortes ({len(set(pacs))} pacientes) x 3 dosis')

    N, niv, nl = datos.n, len(U.NIVELES_VAL), len(lambdas)
    ref = datos.imgs * m
    # índice 0 = ML-EM (lambda 0); 1..nl = MAP-EM
    ssim = np.zeros((nl + 1, niv, N, n_iter), np.float32); nrmse = np.zeros_like(ssim)
    ssim_u = np.zeros((niv, N), np.float32); nrmse_u = np.zeros((niv, N), np.float32)

    t0 = time.time()
    for n, s0, idx, frac, k, y in R.bloques_ruido_val(datos):
        kk = k[:, None, None]
        r = ref[idx]
        # prior de la U-Net (mismas entradas que en el entrenamiento/validación)
        x0 = datos.fbp(y) / kk * datos.mask / scale
        x1 = ((torch.log10(frac) + 1.5) / 0.5)[:, None, None].expand_as(x0)
        p_norm = model(torch.stack([x0, x1], 1))[:, 0] * datos.mask
        p_bq = p_norm * scale
        p_cuentas = p_bq * kk
        sl = slice(s0, s0 + len(idx))
        ssim_u[n, sl] = R.ssim_mask(r, p_bq, m, scale).cpu().numpy()
        nrmse_u[n, sl] = R.nrmse_mask(r, p_bq, m).cpu().numpy()

        gens = [R.mlem(P, y, n_iter)] + [R.mapem(P, y, p_cuentas, R.beta_desde_lambda(P, p_cuentas, lam), n_iter)
                                         for lam in lambdas]
        for j, gen in enumerate(gens):
            for it, x in enumerate(gen):
                xb = x / kk
                ssim[j, n, sl, it] = R.ssim_mask(r, xb, m, scale).cpu().numpy()
                nrmse[j, n, sl, it] = R.nrmse_mask(r, xb, m).cpu().numpy()
        print(f'  dosis {["1/10","1/50","1/100"][n]}, cortes {s0}-{s0+len(idx)-1}  ({(time.time()-t0)/60:.1f} min)')

    np.savez_compressed(f'{out_dir}/metricas_mapem_validacion.npz', ssim=ssim, nrmse=nrmse,
                        ssim_unet=ssim_u, nrmse_unet=nrmse_u, lambdas=np.array([0.0] + list(lambdas)),
                        pacientes=pacs)

    nombres = ['1/10', '1/50', '1/100']
    etiquetas = ['ML-EM'] + [f'λ={l:g}' for l in lambdas]
    print('\nU-Net sola (recalculada aquí; debe coincidir con resumen_unet_validacion.csv):')
    for f in range(niv):
        print(f'  {nombres[f]}: SSIM {ssim_u[f].mean():.4f}  NRMSE {nrmse_u[f].mean():.4f}')

    # tabla larga: por dosis y lambda
    filas = []
    for f in range(niv):
        for j, et in enumerate(etiquetas):
            mu_s, mu_n = ssim[j, f].mean(0), nrmse[j, f].mean(0)
            filas.append({'dosis': nombres[f], 'metodo': et,
                          'SSIM_it100': mu_s[-1], 'NRMSE_it100': mu_n[-1],
                          'SSIM_max': mu_s.max(), 'iter_SSIM_max': int(mu_s.argmax() + 1),
                          'NRMSE_min': mu_n.min(), 'iter_NRMSE_min': int(mu_n.argmin() + 1),
                          'NRMSE_UNet_sola': nrmse_u[f].mean(), 'SSIM_UNet_sola': ssim_u[f].mean()})
    tabla = pd.DataFrame(filas)
    tabla.to_csv(f'{out_dir}/resumen_mapem_validacion.csv', index=False)
    pd.set_option('display.width', 200)
    for col in ['NRMSE_it100', 'SSIM_it100']:
        print(f'\n{col} (media en validación; filas = método, columnas = dosis):')
        print(tabla.pivot(index='metodo', columns='dosis', values=col).reindex(etiquetas)[nombres].round(4).to_string())

    # curvas
    its = np.arange(1, n_iter + 1)
    cm = plt.cm.viridis(np.linspace(0, 0.9, nl))
    fig, ax = plt.subplots(2, 3, figsize=(16, 8), sharex=True)
    for f in range(niv):
        for fila, (arr, arr_u, nom) in enumerate([(ssim, ssim_u, 'SSIM'), (nrmse, nrmse_u, 'NRMSE')]):
            a = ax[fila, f]
            a.plot(its, arr[0, f].mean(0), 'k--', label='ML-EM')
            for j in range(nl):
                a.plot(its, arr[j + 1, f].mean(0), color=cm[j], label=etiquetas[j + 1])
            a.axhline(arr_u[f].mean(), ls=':', c='r', label='U-Net sola')
            a.set_title(f'Dosis {nombres[f]} - {nom}'); a.set_xlabel('iteración'); a.grid(alpha=.3)
            if fila == 1:
                a.set_ylim(0, min(0.6, a.get_ylim()[1]))
    ax[0, 0].legend(fontsize=7, ncol=2)
    plt.tight_layout(); plt.savefig(f'{out_dir}/curvas_mapem_validacion.png', dpi=140); plt.close(fig)
    print('\nGuardado en', out_dir)


if __name__ == '__main__':
    correr()
