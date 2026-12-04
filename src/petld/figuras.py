"""
figuras.py  -  Figuras de ejemplos: imagen low-dose, reconstrucciones y MAPAS DE ERROR
=====================================================================================
Lee el archivo resultados_<grupo>.npz que genera evaluacion.evaluar() (imágenes de ejemplo y métricas por corte).
No carga pacientes ni recalcula nada.

Orden de las 6 imágenes guardadas por corte:  Full dose (referencia) | Low dose (FBP) | EMV it. óptima |
EMV 100 it | U-Net sola | MAP-EM.

Escalas (para poder comparar):
  - imágenes: misma escala de grises en las 6 imágenes de una fila (0 .. percentil 99,5 de la referencia).
  - mapas de error |reconstrucción - referencia| en Bq/mL: UNA escala única para TODOS los mapas de las tres
    dosis, igual a ERR_FRAC x (máximo de esos percentiles de la referencia). Un barra de color común lo indica.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from . import config as C

TITULOS = ['Full dose\n(referencia)', 'Low dose\n(FBP, entrada)', 'EMV\nit. óptima', 'EMV\n100 it',
           'U-Net\nsola', 'MAP-EM\n(λ=1)']
ERR_FRAC = 0.4          # fracción del máximo de la referencia que satura el mapa de error


def _quitar_ejes(a):
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)


def ejemplos_y_mapas_error(ruta_npz, out_dir, grupo):
    d = np.load(ruta_npz)
    ej, idx, opt = d['ejemplos'], d['ej_idx'], d['iter_emv_opt']
    niv, nq = ej.shape[0], ej.shape[1]
    nombres = C.NOMBRES_DOSIS
    vmax_ref = np.array([[np.percentile(ej[f, q, 0], 99.5) for q in range(nq)] for f in range(niv)])
    vmax_err = ERR_FRAC * vmax_ref.max()

    for f in range(niv):
        # ---------------- imágenes ----------------
        fig, ax = plt.subplots(nq, 6, figsize=(13, 2.7 * nq))
        ax = np.atleast_2d(ax)
        for q in range(nq):
            i = idx[q]
            met = [None,
                   (d['fbp_n'][f, i], d['fbp_s'][f, i]),
                   (d['em_n'][f, i, opt[f] - 1], d['em_s'][f, i, opt[f] - 1]),
                   (d['em_n'][f, i, -1], d['em_s'][f, i, -1]),
                   (d['un_n'][f, i], d['un_s'][f, i]),
                   (d['mp_n'][f, i, -1], d['mp_s'][f, i, -1])]
            for c in range(6):
                a = ax[q, c]
                a.imshow(ej[f, q, c], cmap='gray', vmin=0, vmax=vmax_ref[f, q]); _quitar_ejes(a)
                if q == 0:
                    a.set_title(TITULOS[c], fontsize=9)
                if met[c] is not None:
                    a.set_xlabel(f'NRMSE {met[c][0]:.3f}  SSIM {met[c][1]:.3f}', fontsize=7)
        fig.suptitle(f'Dosis {nombres[f]} ({grupo}): dosis completa vs. baja dosis y reconstrucciones '
                     '(misma escala de grises en cada fila; métricas del corte bajo cada imagen)', fontsize=9)
        plt.tight_layout()
        plt.savefig(f'{out_dir}/fig_ejemplos_{grupo}_{nombres[f].replace("/", "_")}.png', dpi=130)
        plt.close(fig)

        # ---------------- mapas de error ----------------
        fig, ax = plt.subplots(nq, 6, figsize=(14.5, 2.7 * nq), squeeze=False)
        for q in range(nq):
            ref = ej[f, q, 0]
            ax[q, 0].imshow(ref, cmap='gray', vmin=0, vmax=vmax_ref[f, q]); _quitar_ejes(ax[q, 0])
            if q == 0:
                ax[q, 0].set_title('Full dose\n(referencia)', fontsize=9)
            for c in range(1, 6):
                err = np.abs(ej[f, q, c] - ref)
                im = ax[q, c].imshow(err, cmap='inferno', vmin=0, vmax=vmax_err); _quitar_ejes(ax[q, c])
                if q == 0:
                    ax[q, c].set_title('|error|\n' + TITULOS[c].replace('\n', ' '), fontsize=9)
        fig.suptitle(f'Dosis {nombres[f]} ({grupo}): mapas de error |reconstrucción - referencia| '
                     f'(Bq/mL), misma escala en todos los mapas y dosis', fontsize=9)
        plt.tight_layout(rect=(0, 0, 0.9, 0.97))
        cb = fig.add_axes([0.915, 0.12, 0.012, 0.72])
        fig.colorbar(im, cax=cb).set_label('|error| (Bq/mL)', fontsize=8)
        plt.savefig(f'{out_dir}/fig_mapas_error_{grupo}_{nombres[f].replace("/", "_")}.png', dpi=130)
        plt.close(fig)

    # ---------------- un corte: dosis completa y baja dosis a las tres dosis ----------------
    q = 0
    fig, ax = plt.subplots(1, 1 + niv, figsize=(3 * (1 + niv), 3.5))
    ax[0].imshow(ej[0, q, 0], cmap='gray', vmin=0, vmax=vmax_ref[0, q]); ax[0].set_title('Full dose\n(referencia)', fontsize=9)
    for f in range(niv):
        ax[1 + f].imshow(ej[f, q, 1], cmap='gray', vmin=0, vmax=vmax_ref[0, q])
        ax[1 + f].set_title(f'Low dose {nombres[f]}\n(FBP)', fontsize=9)
    for a in ax:
        _quitar_ejes(a)
    plt.tight_layout(); plt.savefig(f'{out_dir}/fig_ruido_ejemplo_{grupo}.png', dpi=130); plt.close(fig)
