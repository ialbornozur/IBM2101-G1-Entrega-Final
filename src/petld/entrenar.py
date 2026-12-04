"""
entrenar.py  -  Bucle de entrenamiento y evaluación de la U-Net (prior anatómico p)
==========================================================================

Qué aprende: dada la FBP de baja dosis (+ canal con la dosis), estimar la imagen de
dosis normal. Esa salida es el prior p del MAP-EM:  p_en_cuentas = salida * SCALE * k.

Decisiones:
  - Arquitectura: U-Net de 4 niveles (128 > 64 > 32 > 16), canales 32-64-128-256,
    GroupNorm + SiLU, 2 canales de entrada, 1 de salida, salida no negativa (softplus beta=20).
  - Pérdida: L1 dentro de la máscara, en escala normalizada (img / SCALE).
  - Entrenamiento: solo 'entrenamiento'. Dosis log-uniforme 1/100..1/10 y ruido NUEVO en cada lote.
    Aumento: volteo izquierda-derecha al azar.
  - Validación (cada época): ruido FIJO en 1/10, 1/50, 1/100 sobre los 109 pacientes de validación.
    Se guarda el MEJOR modelo según el NRMSE medio de validación. 'prueba' no se toca.
  - Se guarda 'ultimo.pt' cada época (reanudable si Colab se desconecta) y 'mejor.pt'.
  - Al final: SSIM y NRMSE en Bq/mL (data_range = SCALE, igual que la línea base) de la U-Net
    y de la FBP de entrada, por dosis, en validación.

Uso: desde main.ipynb (ENTRENAR = True) o  python -m petld.entrenar
"""
import os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import config as C
from . import datos as U
from . import ruido_fbp as G
from .unet import UNet, BASE

EPOCAS = 80      # NO cambiar al reanudar: la tasa de aprendizaje decae hasta 0 en la última época
BATCH = 16
LR = 1e-3
SEED = C.SEED_ENTRENAMIENTO
OUT_ENTRENAR = f'{C.RESULTS_DIR}/entrenamiento'   # aquí se guardan los pesos NUEVOS (no pisan assets/)


# --------------------------------- MÉTRICAS ------------------------------
def l1_mask(p, t, m):
    return ((p - t).abs() * m).sum() / m.sum()

def nrmse_gpu(p, t, m):
    """NRMSE por muestra dentro de la máscara (la escala SCALE se cancela)."""
    num = (((p - t) * m) ** 2).flatten(1).sum(1).sqrt()
    den = ((t * m) ** 2).flatten(1).sum(1).sqrt()
    return num / den

@torch.no_grad()
def validar(model, va, bs=128):
    model.eval()
    niv = len(U.NIVELES_VAL)
    nr = torch.zeros(niv, device=va.dev); nr_f = torch.zeros(niv, device=va.dev)
    l1 = torch.zeros(niv, device=va.dev)
    for x, t, m, k, frac, nivel in va.iterar_val(bs):
        p = model(x)
        n_p, n_f = nrmse_gpu(p, t, m), nrmse_gpu(x[:, :1], t, m)
        for n in range(niv):
            sel = nivel == n
            nr[n] += n_p[sel].sum(); nr_f[n] += n_f[sel].sum()
            l1[n] += (((p - t).abs() * m).flatten(1).sum(1) / m.flatten(1).sum(1))[sel].sum()
    return (nr / va.n).cpu().numpy(), (nr_f / va.n).cpu().numpy(), (l1 / va.n).cpu().numpy()


# --------------------------------- ENTRENAR ------------------------------
def entrenar(epocas=EPOCAS, batch=BATCH, max_pacientes=None, reanudar=True):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = True
    out = OUT_ENTRENAR
    os.makedirs(out, exist_ok=True)

    div = pd.read_csv(U.DIVISION_CSV)
    scale = U.obtener_scale(div)
    tr, va, ptr, pva = G.crear_datos_gpu(div, scale, dev, max_pacientes)
    print(f'Dispositivo: {dev} | entrenamiento {tr.n} cortes ({len(set(ptr))} pac.) | '
          f'validación {va.n} cortes ({len(set(pva))} pac.) | SCALE = {scale:.1f}')

    model = UNet().to(dev)
    print(f'Parámetros de la U-Net: {sum(p.numel() for p in model.parameters())/1e6:.2f} M')
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epocas)

    ruta_ult, ruta_mej = os.path.join(out, 'ultimo.pt'), os.path.join(out, 'mejor.pt')
    ruta_log = os.path.join(out, 'log_entrenamiento.csv')
    ep0, mejor, log = 0, np.inf, []
    if reanudar and os.path.exists(ruta_ult):
        ck = torch.load(ruta_ult, map_location=dev)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        ep0, mejor, log = ck['epoca'], ck['mejor'], ck['log']
        print(f'Reanudando desde la época {ep0} (mejor NRMSE de validación = {mejor:.4f})')

    nr0, nrf0, _ = validar(model, va)
    print(f'Referencia: NRMSE de la FBP de entrada en validación (1/10, 1/50, 1/100) = '
          f'{np.round(nrf0, 3)}')

    for ep in range(ep0, epocas):
        t0 = time.time()
        model.train()
        perm = torch.randperm(tr.n)
        suma, nb = 0.0, 0
        for s in range(0, tr.n - batch + 1, batch):
            x, t, m, k, frac = tr.lote_train(perm[s:s + batch])
            volt = torch.rand(len(x), device=dev) < 0.5                  # volteo izquierda-derecha
            x = torch.where(volt[:, None, None, None], x.flip(-1), x)
            t = torch.where(volt[:, None, None, None], t.flip(-1), t)
            m = torch.where(volt[:, None, None, None], m.flip(-1), m)
            loss = l1_mask(model(x), t, m)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            suma += loss.item(); nb += 1
        sched.step()
        nr, _, l1v = validar(model, va)
        fila = {'epoca': ep + 1, 'train_L1': suma / nb, 'val_L1': float(l1v.mean()),
                'val_NRMSE_1/10': float(nr[0]), 'val_NRMSE_1/50': float(nr[1]),
                'val_NRMSE_1/100': float(nr[2]),
                'val_NRMSE_medio': float(nr.mean()), 'lr': float(opt.param_groups[0]['lr']),
                'seg': float(time.time() - t0)}
        log.append(fila)
        es_mejor = fila['val_NRMSE_medio'] < mejor
        if es_mejor:
            mejor = fila['val_NRMSE_medio']
            torch.save({'model': model.state_dict(), 'epoca': ep + 1, 'scale': scale}, ruta_mej)
        torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                    'epoca': ep + 1, 'mejor': mejor, 'log': log}, ruta_ult)
        pd.DataFrame(log).to_csv(ruta_log, index=False)
        print(f"[{ep+1:3d}/{epocas}] train L1 {fila['train_L1']:.4f} | val NRMSE "
              f"{nr[0]:.3f} / {nr[1]:.3f} / {nr[2]:.3f} (medio {nr.mean():.3f})"
              f"{'  *mejor*' if es_mejor else ''} | {fila['seg']:.0f} s")

    evaluar_final(model, va, ruta_mej, scale, out, dev, ruta_log)


# ---------------------------------- EVALUACIÓN ---------------------------
@torch.no_grad()
def evaluar_final(model, va, ruta_mej, scale, out, dev, ruta_log=None):
    """Mejor modelo en validación: SSIM y NRMSE en Bq/mL, U-Net vs FBP de entrada, por dosis."""
    from skimage.metrics import structural_similarity
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    model.load_state_dict(torch.load(ruta_mej, map_location=dev)['model'])
    model.eval()
    m = va.mask.cpu().numpy().astype(bool)
    N, niv = va.n, len(U.NIVELES_VAL)
    P = np.zeros((N * niv, 128, 128), np.float32); X = np.zeros_like(P)
    j = 0                                   # orden de iterar_val: j = nivel * N + corte
    for x, t, mm, k, frac, nivel in va.iterar_val(128):
        b = len(x)
        P[j:j + b] = model(x)[:, 0].cpu().numpy() * scale * m
        X[j:j + b] = x[:, 0].cpu().numpy() * scale * m
        j += b
    ref = (va.imgs.cpu().numpy() * m).astype(np.float64)

    def metricas(R, nivel):
        s, n = [], []
        for i in range(N):
            r, a = ref[i], R[nivel * N + i].astype(np.float64)
            _, mapa = structural_similarity(r, a, data_range=scale, full=True)
            s.append(mapa[m].mean()); n.append(np.linalg.norm((a - r)[m]) / np.linalg.norm(r[m]))
        return np.mean(s), np.mean(n)

    filas = []
    for n, nom in enumerate(['1/10', '1/50', '1/100']):
        sf, nf = metricas(X, n); su, nu = metricas(P, n)
        filas.append({'dosis': nom, 'FBP_SSIM': sf, 'FBP_NRMSE': nf, 'UNet_SSIM': su, 'UNet_NRMSE': nu})
    tabla = pd.DataFrame(filas)
    tabla.to_csv(os.path.join(out, 'resumen_unet_validacion.csv'), index=False)
    print(f'\nMejor modelo, validación completa ({N} cortes por dosis):')
    print(tabla.to_string(index=False))

    # curvas de entrenamiento
    log = pd.read_csv(ruta_log or os.path.join(out, 'log_entrenamiento.csv'))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(log['epoca'], log['train_L1'], label='entrenamiento'); ax[0].plot(log['epoca'], log['val_L1'], label='validación')
    ax[0].set_title('Pérdida L1 (normalizada)'); ax[0].set_xlabel('época'); ax[0].legend(); ax[0].grid(alpha=.3)
    for c in ['val_NRMSE_1/10', 'val_NRMSE_1/50', 'val_NRMSE_1/100']:
        ax[1].plot(log['epoca'], log[c], label=c.replace('val_NRMSE_', 'dosis '))
    ax[1].set_title('NRMSE de validación'); ax[1].set_xlabel('época'); ax[1].legend(); ax[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(out, 'curvas_entrenamiento.png'), dpi=130); plt.close(fig)

    # ejemplos: entrada / U-Net / objetivo (4 cortes, 3 dosis)
    rng = np.random.default_rng(1)
    idx = rng.choice(N, 4, replace=False)
    vmax = np.percentile(ref[idx], 99.5)
    fig, ax = plt.subplots(4, 9, figsize=(18, 8.4))
    for r, i in enumerate(idx):
        for n in range(niv):
            for c, (im, tt) in enumerate([(X[n * N + i], 'FBP'), (P[n * N + i], 'U-Net'), (ref[i], 'objetivo')]):
                a = ax[r, n * 3 + c]; a.imshow(im, cmap='gray', vmin=0, vmax=vmax); a.axis('off')
                if r == 0:
                    a.set_title(f'{["1/10","1/50","1/100"][n]} {tt}', fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(out, 'ejemplos_unet_validacion.png'), dpi=110); plt.close(fig)
    print('Guardado en', out)


def evaluar_pesos(ruta_pesos=None, ruta_log=None, out=None, max_pacientes=None):
    """Evalúa unos pesos YA entrenados en VALIDACIÓN (sin entrenar): tabla SSIM/NRMSE de la U-Net vs la FBP de
    entrada, curvas de entrenamiento (desde el historial) y ejemplos. Usa solo datos de validación."""
    ruta_pesos = ruta_pesos or C.RUTA_PESOS
    ruta_log = ruta_log or C.RUTA_HISTORIAL
    out = out or f'{C.RESULTS_DIR}/validacion'
    os.makedirs(out, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    div = pd.read_csv(U.DIVISION_CSV)
    scale = U.obtener_scale(div)
    iva, sva, pva = U.cargar_grupo(div, 'validacion', max_pacientes)
    va = G.DatosGPU(iva, sva, scale, dev)
    va.preparar_val()
    model = UNet().to(dev)
    ck = torch.load(ruta_pesos, map_location=dev)
    assert abs(ck['scale'] - scale) < 1e-3, 'SCALE de los pesos distinto al de los datos'
    model.load_state_dict(ck['model'])
    print(f'Pesos cargados (época {ck["epoca"]}). Validación: {va.n} cortes x 3 dosis')
    evaluar_final(model, va, ruta_pesos, scale, out, dev, ruta_log)


if __name__ == '__main__':
    entrenar()
