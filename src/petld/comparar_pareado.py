"""
comparar_pareado.py  -  ¿MAP-EM mejora de verdad a la U-Net sola? (validación, sin recalcular nada)
====================================================================================================
Lee results/validacion/metricas_mapem_validacion.npz y compara, corte a corte y sobre los MISMOS sinogramas,
cada MAP-EM (iteración final) contra la U-Net sola.

  diferencia NRMSE = NRMSE_UNet - NRMSE_MAPEM      (positivo = MAP-EM mejor)
  diferencia SSIM  = SSIM_MAPEM - SSIM_UNet        (positivo = MAP-EM mejor)

Los 10 cortes de un paciente se parecen, así que no son independientes: se promedia por paciente y el
intervalo de confianza del 95 % sale de un bootstrap REMUESTREANDO PACIENTES (10.000 réplicas).
También se da el porcentaje de cortes en que MAP-EM es mejor.

Uso: desde main.ipynb:  comparar_pareado.main()
"""
import numpy as np
import pandas as pd
from . import config as C

LAMBDA_MIN = 0.1       # solo se reportan los lambda >= este valor
N_BOOT = 10000


def ic_bootstrap(valores_por_paciente, rng):
    n = len(valores_por_paciente)
    medias = valores_por_paciente[rng.integers(0, n, size=(N_BOOT, n))].mean(1)
    return np.percentile(medias, [2.5, 97.5])


def main():
    ruta = f'{C.RESULTS_DIR}/validacion/metricas_mapem_validacion.npz'
    d = np.load(ruta)
    ssim, nrmse, ssim_u, nrmse_u = d['ssim'], d['nrmse'], d['ssim_unet'], d['nrmse_unet']
    lambdas, pacs = d['lambdas'], d['pacientes']
    unicos = np.unique(pacs)
    por_pac = [np.flatnonzero(pacs == p) for p in unicos]
    rng = np.random.default_rng(0)
    nombres = ['1/10', '1/50', '1/100']
    filas = []
    for f in range(nrmse.shape[1]):
        for j, lam in enumerate(lambdas):
            if lam < LAMBDA_MIN:
                continue
            d_n = nrmse_u[f] - nrmse[j, f, :, -1]              # >0: MAP-EM mejor
            d_s = ssim[j, f, :, -1] - ssim_u[f]
            fila = {'dosis': nombres[f], 'lambda': lam}
            for nom, dif, base in [('NRMSE', d_n, nrmse_u[f]), ('SSIM', d_s, ssim_u[f])]:
                pp = np.array([dif[i].mean() for i in por_pac])
                lo, hi = ic_bootstrap(pp, rng)
                fila[f'{nom}_mejora_media'] = dif.mean()
                fila[f'{nom}_IC95_bajo'] = lo
                fila[f'{nom}_IC95_alto'] = hi
                fila[f'{nom}_%cortes_mejor'] = 100 * (dif > 0).mean()
                if nom == 'NRMSE':
                    fila['NRMSE_mejora_relativa_%'] = 100 * dif.mean() / base.mean()
            fila['IC_NRMSE_excluye_0'] = bool(fila['NRMSE_IC95_bajo'] > 0)
            filas.append(fila)
    t = pd.DataFrame(filas)
    t.to_csv(f'{C.RESULTS_DIR}/validacion/comparacion_pareada.csv', index=False)
    pd.set_option('display.width', 220)
    cols = ['dosis', 'lambda', 'NRMSE_mejora_media', 'NRMSE_IC95_bajo', 'NRMSE_IC95_alto',
            'NRMSE_mejora_relativa_%', 'NRMSE_%cortes_mejor', 'SSIM_mejora_media', 'IC_NRMSE_excluye_0']
    print(f'MAP-EM (iteración {nrmse.shape[-1]}) vs U-Net sola. Mejora positiva = MAP-EM mejor.')
    print(f'{len(unicos)} pacientes, {nrmse.shape[2]} cortes por dosis; IC 95 % por bootstrap de pacientes.\n')
    print(t[cols].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
