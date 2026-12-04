"""
recon.py  -  ML-EM y MAP-EM en GPU (operador exacto de operador.py), métricas en GPU,
                 verificación numérica del fundamento y línea base EMV sobre TODA la validación
=============================================================================================
Requiere en la misma carpeta: operador.py, unet_datos.py, unet_datos_gpu.py (y A_sparse.npz en Drive).

FUNDAMENTO (para el informe)
----------------------------
Modelo:  y_i ~ Poisson((A x)_i + rho).   Log-verosimilitud  L(x) = sum_i y_i ln((Ax)_i+rho) - ((Ax)_i+rho).
Con s = A^T 1 y la imagen intermedia   x_EM = x^n / s * A^T( y / (A x^n + rho) )   (un paso de ML-EM),
el algoritmo EM minoriza L con una función SEPARABLE por píxel:
        Q_j(x_j | x^n) = s_j ( x_EM_j ln x_j - x_j ) + const        (L(x) >= Q(x|x^n), con igualdad en x^n)
Con el objetivo MAP   Phi(x) = L(x) - sum_j (beta/2)(x_j - p_j)^2   (penalización también separable)
el paso M es EXACTO píxel a píxel:   maximizar  Q_j - (beta/2)(x_j - p_j)^2
        derivada = 0  ->   beta x^2 + (s_j - beta p_j) x - s_j x_EM_j = 0
        x^{n+1}_j = [ (beta p_j - s_j) + sqrt( (s_j - beta p_j)^2 + 4 beta s_j x_EM_j ) ] / (2 beta)
Es la raíz positiva única (x_EM >= 0), así que x^{n+1} > 0, y por ser un EM generalizado
Phi(x^{n+1}) >= Phi(x^n)  (con A^T exacto). beta -> 0 recupera ML-EM.  [A diferencia de OSL de Green, aquí
no hay aproximación ni denominadores que puedan hacerse negativos.]

PARAMETRIZACIÓN DE BETA: beta = lambda * s_medio / p_medio  (por corte; adimensional en lambda).
lambda = 0 -> ML-EM; lambda grande -> x -> p.
"""
import os, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from . import config as C
from . import datos as U
from . import ruido_fbp as G
from . import operador as O

RHO = 1e-6
N_ITER = 100
OUT_DIR = f'{C.RESULTS_DIR}/validacion'


# ------------------------------- ALGORITMOS ------------------------------
def _x_em(P, x, y, rho):
    s = torch.where(P.mask, P.sens, torch.ones_like(P.sens))
    return x / s * P.adj(y / (P.fwd(x) + rho)) * P.mask


def mlem(P, y, n_iter=N_ITER, rho=RHO):
    """Rinde x^1..x^n (escala de cuentas). Inicio: unos dentro de la máscara."""
    x = P.mask.float()[None].expand(y.shape[0], -1, -1).clone()
    for _ in range(n_iter):
        x = _x_em(P, x, y, rho)
        yield x


def beta_desde_lambda(P, p, lam):
    """beta por corte [B,1,1] = lambda * s_medio / p_medio (p dentro de la máscara, escala de cuentas)."""
    m = P.mask.float()
    p_med = (p * m).flatten(1).sum(1) / m.sum()
    s_med = (P.sens * m).sum() / m.sum()
    return (lam * s_med / p_med.clamp_min(1e-12))[:, None, None]


def mapem(P, y, p, beta, n_iter=N_ITER, rho=RHO):
    """MAP-EM con paso M exacto (ver fundamento arriba). p y beta en escala de cuentas / [B,1,1]."""
    m = P.mask.float()
    s = torch.where(P.mask, P.sens, torch.ones_like(P.sens))[None]
    beta = torch.as_tensor(beta, device=y.device, dtype=y.dtype).clamp_min(1e-12)
    x = m[None].expand(y.shape[0], -1, -1).clone()
    for _ in range(n_iter):
        xe = _x_em(P, x, y, rho)
        a = s - beta * p
        D = torch.sqrt(a * a + 4 * beta * s * xe)
        # dos formas algebraicamente iguales; se usa la estable según el signo de a
        x = torch.where(a >= 0, 2 * s * xe / (a + D).clamp_min(1e-30), (-a + D) / (2 * beta)) * m
        yield x


def phi_map(P, x, y, p=None, beta=0.0, rho=RHO):
    """Objetivo MAP en float64 (beta=0 -> log-verosimilitud)."""
    ax = P.fwd(x).double() + rho
    val = (y.double() * torch.log(ax) - ax).flatten(1).sum(1)
    if p is not None:
        b = torch.as_tensor(beta, device=x.device).double()
        val = val - 0.5 * (b * ((x - p).double() ** 2) * P.mask).flatten(1).sum(1)
    return val


# --------------------------------- MÉTRICAS ------------------------------
_IDX = {}
def _uniform7(x):
    """scipy.ndimage.uniform_filter(size=7, mode='reflect') sobre [B,128,128]."""
    n = x.shape[-1]
    if (n, x.device) not in _IDX:
        _IDX[(n, x.device)] = torch.from_numpy(np.pad(np.arange(n), 3, mode='symmetric')).to(x.device)
    i = _IDX[(n, x.device)]
    return F.avg_pool2d(x[:, i][:, :, i][:, None], 7, stride=1)[:, 0]


def ssim_mask(ref, x, mask, data_range):
    """Igual que skimage.structural_similarity(full=True) promediado en la máscara.
    Se normaliza por data_range (el SSIM es invariante si C1 y C2 escalan igual)."""
    r, a = ref / data_range, x / data_range
    NP = 49; cov = NP / (NP - 1)
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    ux, uy = _uniform7(a), _uniform7(r)
    vx = cov * (_uniform7(a * a) - ux * ux)
    vy = cov * (_uniform7(r * r) - uy * uy)
    vxy = cov * (_uniform7(a * r) - ux * uy)
    S = ((2 * ux * uy + C1) * (2 * vxy + C2)) / ((ux ** 2 + uy ** 2 + C1) * (vx + vy + C2))
    m = mask.float()
    return (S * m).flatten(1).sum(1) / m.sum()


def nrmse_mask(ref, x, mask):
    m = mask.float()
    return (((x - ref) * m) ** 2).flatten(1).sum(1).sqrt() / ((ref * m) ** 2).flatten(1).sum(1).sqrt()


# ------------------------- RUIDO IDÉNTICO AL DE LA U-NET -----------------
def bloques_ruido_val(datos, bloque=64, semilla=None):
    """Rinde (nivel, s0, idx, frac, k, y) EN EL MISMO ORDEN y con el mismo generador que
    DatosGPU.preparar_val: el sinograma ruidoso es idéntico al que vio la U-Net en validación.
    (semilla=None usa la de validación; la evaluación final pasa otra distinta.)"""
    g = torch.Generator(device=datos.dev)
    g.manual_seed(U.SEED_VAL if semilla is None else semilla)
    for n, frac_n in enumerate(U.NIVELES_VAL):
        for s0 in range(0, datos.n, bloque):
            idx = torch.arange(s0, min(s0 + bloque, datos.n), device=datos.dev)
            frac = torch.full((len(idx),), frac_n, device=datos.dev)
            k = (U.N_FULL * frac) / datos.stot[idx]
            y = torch.poisson(datos.sinos[idx] * k[:, None, None], generator=g)
            yield n, s0, idx, frac, k, y


# ------------------------- VERIFICACIÓN DEL FUNDAMENTO -------------------
def cargar_validacion(max_pacientes=None):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    div = pd.read_csv(U.DIVISION_CSV)
    scale = U.obtener_scale(div)
    imgs, sinos, pacs = U.cargar_grupo(div, 'validacion', max_pacientes)
    return dev, scale, G.DatosGPU(imgs, sinos, scale, dev), pacs


@torch.no_grad()
def verificar_fundamento(P, datos, n_iter=40):
    print('\n== Verificación numérica del fundamento ==')
    idx = torch.arange(min(8, datos.n), device=datos.dev)
    frac = torch.full((len(idx),), 1 / 50, device=datos.dev)
    k = (U.N_FULL * frac) / datos.stot[idx]
    g = torch.Generator(device=datos.dev); g.manual_seed(1)
    y = torch.poisson(datos.sinos[idx] * k[:, None, None], generator=g)
    p_ideal = datos.imgs[idx] * k[:, None, None] * P.mask
    p_malo = p_ideal * 1.4                                  # prior equivocado a propósito

    def serie(gen, **kw):
        return torch.stack([phi_map(P, x, y, **kw) for x in gen])    # [iter, B]

    def reporte(nombre, ph):
        d = ph[1:] - ph[:-1]
        sube = (ph[-1] - ph[0]).abs().max().item()
        print(f'  {nombre}: mayor DISMINUCIÓN entre iteraciones = {max(0.0, -d.min().item()):.2e} '
              f'(aumento total {sube:.2e}) -> monótono: {bool((d >= -1e-5 * (ph[-1]-ph[0]).abs()).all())}')

    reporte('ML-EM, log-verosimilitud     ', serie(mlem(P, y, n_iter)))
    for nom, p in [('prior ideal', p_ideal), ('prior equivocado (x1.4)', p_malo)]:
        for lam in [0.1, 1.0, 10.0]:
            b = beta_desde_lambda(P, p, lam)
            reporte(f'MAP-EM {nom:24s} lambda={lam:<4}', serie(mapem(P, y, p, b, n_iter), p=p, beta=b))
    # lambda muy chico debe parecerse a ML-EM; lambda enorme debe acercarse a p
    x_ml = list(mlem(P, y, n_iter))[-1]
    x_mp = list(mapem(P, y, p_malo, beta_desde_lambda(P, p_malo, 1e-9), n_iter))[-1]
    print(f'  lambda=1e-9 vs ML-EM: diferencia relativa = {((x_mp-x_ml).norm()/x_ml.norm()).item():.1e}   (debe ser ~0)')
    x_big = list(mapem(P, y, p_malo, beta_desde_lambda(P, p_malo, 1e6), n_iter))[-1]
    print(f'  lambda=1e6 vs p: diferencia relativa = {((x_big-p_malo*P.mask).norm()/p_malo.norm()).item():.1e}   (debe ser ~0)')

    # SSIM GPU vs skimage
    from skimage.metrics import structural_similarity as ssim_sk
    rng = np.random.default_rng(0)
    m = P.mask.cpu().numpy()
    difs = []
    for i in rng.choice(datos.n, size=min(8, datos.n), replace=False):
        ref = (datos.imgs[i] * datos.mask).cpu().numpy().astype(np.float64)
        a = ref + rng.normal(0, 0.05 * ref.max(), ref.shape) * m
        _, mapa = ssim_sk(ref, a, data_range=datos.scale, full=True)
        s_gpu = ssim_mask(torch.from_numpy(ref).float()[None].to(datos.dev),
                          torch.from_numpy(a).float()[None].to(datos.dev), P.mask, datos.scale).item()
        difs.append(abs(mapa[m].mean() - s_gpu))
    print(f'SSIM en GPU vs skimage: diferencia máxima = {max(difs):.1e}   (esperado < 1e-4)')


# -------------------------- LÍNEA BASE EMV EN GPU ------------------------
@torch.no_grad()
def linea_base_gpu(max_pacientes=None, n_iter=N_ITER, verificar=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(OUT_DIR, exist_ok=True)
    dev, scale, datos, pacs = cargar_validacion(max_pacientes)
    P = O.ProyectorGPU(dev)
    if verificar:
        verificar_fundamento(P, datos)
    N, niv = datos.n, len(U.NIVELES_VAL)
    print(f'\n== Línea base ML-EM en GPU: {N} cortes de validación ({len(set(pacs))} pacientes) x {niv} dosis ==')
    m = P.mask
    ref = datos.imgs * m
    ssim_em = np.zeros((niv, N, n_iter), np.float32); nrmse_em = np.zeros_like(ssim_em)
    ssim_fbp = np.zeros((niv, N), np.float32); nrmse_fbp = np.zeros_like(ssim_fbp)
    # para comprobar que el ruido es idéntico al de la U-Net
    datos.preparar_val()
    ident, total = 0, 0
    t0 = time.time()
    for n, s0, idx, frac, k, y in bloques_ruido_val(datos):
        kk = k[:, None, None]
        xf = datos.fbp(y) / kk
        ident += int(torch.equal(xf * datos.mask / scale, datos.val_x0[n * N + s0: n * N + s0 + len(idx)])); total += 1
        r = ref[idx]
        ssim_fbp[n, s0:s0 + len(idx)] = ssim_mask(r, xf * m, m, scale).cpu().numpy()
        nrmse_fbp[n, s0:s0 + len(idx)] = nrmse_mask(r, xf * m, m).cpu().numpy()
        for it, x in enumerate(mlem(P, y, n_iter)):
            xb = x / kk
            ssim_em[n, s0:s0 + len(idx), it] = ssim_mask(r, xb, m, scale).cpu().numpy()
            nrmse_em[n, s0:s0 + len(idx), it] = nrmse_mask(r, xb, m).cpu().numpy()
        print(f'  dosis {["1/10","1/50","1/100"][n]}, cortes {s0}-{s0+len(idx)-1}  ({(time.time()-t0)/60:.1f} min)')
    print(f'Ruido idéntico al de la U-Net en {ident} de {total} bloques (debe ser todos)')
    np.savez_compressed(f'{OUT_DIR}/metricas_emv_validacion.npz', ssim_em=ssim_em, nrmse_em=nrmse_em,
                        ssim_fbp=ssim_fbp, nrmse_fbp=nrmse_fbp, pacientes=pacs)

    # resumen y curvas
    nombres, cuentas = ['1/10', '1/50', '1/100'], [U.N_FULL * f for f in U.NIVELES_VAL]
    its = np.arange(1, n_iter + 1)
    ruta_u = f'{OUT_DIR}/resumen_unet_validacion.csv'
    unet = pd.read_csv(ruta_u) if os.path.exists(ruta_u) else None
    fig, ax = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    filas = []
    for f in range(niv):
        for fila, (em, fb, nom, col) in enumerate([(ssim_em[f], ssim_fbp[f], 'SSIM', 'UNet_SSIM'),
                                                   (nrmse_em[f], nrmse_fbp[f], 'NRMSE', 'UNet_NRMSE')]):
            a = ax[fila, f]; mu, sd = em.mean(0), em.std(0)
            a.plot(its, mu, label='ML-EM (media)'); a.fill_between(its, mu - sd, mu + sd, alpha=.25, label='±1 DE')
            a.axhline(fb.mean(), ls='--', c='k', label='FBP')
            if unet is not None:
                a.axhline(unet[col][f], ls=':', c='C3', label='U-Net sola')
            a.set_title(f'Dosis {nombres[f]} ({cuentas[f]:.0e} cuentas) - {nom}'); a.set_xlabel('iteración'); a.grid(alpha=.3)
            if f == 0 and fila == 0:
                a.legend()
        filas.append({'dosis': nombres[f], 'n_cortes': N,
                      'FBP_SSIM': ssim_fbp[f].mean(), 'FBP_NRMSE': nrmse_fbp[f].mean(),
                      'EM_SSIM_max(media)': ssim_em[f].mean(0).max(), 'iter_SSIM_max': int(ssim_em[f].mean(0).argmax() + 1),
                      'EM_SSIM_it100': ssim_em[f][:, -1].mean(),
                      'EM_NRMSE_min(media)': nrmse_em[f].mean(0).min(), 'iter_NRMSE_min': int(nrmse_em[f].mean(0).argmin() + 1),
                      'EM_NRMSE_it100': nrmse_em[f][:, -1].mean()})
    plt.tight_layout(); plt.savefig(f'{OUT_DIR}/semiconvergencia_gpu.png', dpi=150); plt.close(fig)
    tabla = pd.DataFrame(filas)
    tabla.to_csv(f'{OUT_DIR}/resumen_emv_gpu.csv', index=False)
    print(tabla.T.to_string())
    print('Guardado en', OUT_DIR)


if __name__ == '__main__':
    linea_base_gpu()
