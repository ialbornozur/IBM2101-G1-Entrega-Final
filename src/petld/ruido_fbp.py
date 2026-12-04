"""
unet_datos_gpu.py  -  Pipeline de datos de la U-Net EN GPU (reemplaza al DataLoader con skimage)
=============================================================================================
Motivo: con skimage en CPU, solo leer los datos tomaba ~4,9 min por época. Aquí el ruido
Poisson y el FBP rampa se calculan en GPU, con los sinogramas ya cargados en la memoria
de la GPU.

El FBP en torch replica paso a paso skimage.transform.iradon(circle=True, filter_name='ramp'):
relleno del sinograma al cuadrado de la diagonal, filtro de Fourier idéntico, retroproyección
con interpolación lineal y el factor pi / (2 * n_ángulos). verificar() lo compara contra skimage.

Mismas decisiones que unet_datos.py (este archivo debe estar en la misma carpeta, porque importa
de él la carga de datos, la máscara y las constantes):
  - Solo 'entrenamiento' y 'validacion'. Nunca se carga 'prueba'.
  - Entrenamiento: dosis log-uniforme en [1/100, 1/10] de N_FULL=1e7 y ruido nuevo en cada lote.
  - Validación: ruido FIJO (generador con semilla) en los niveles 1/10, 1/50, 1/100.
  - Entrada: 2 canales [FBP/k/SCALE * máscara, dosis codificada en [-1, 1]]. Objetivo: img/SCALE * máscara.

Uso:  !python unet_datos_gpu.py     (verificación)
"""
import os, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from . import datos as U


# ------------------------------- FBP EN TORCH -----------------------------
class FBPGPU:
    def __init__(self, device, n_det=128, theta=U.THETA):
        self.device = device
        self.n_det = n_det
        self.n_ang = len(theta)
        # --- relleno del sinograma al cuadrado de la diagonal (circle=True) ---
        diag = int(np.ceil(np.sqrt(2) * n_det))
        pad = diag - n_det
        pad_antes = diag // 2 - n_det // 2
        self.diag, self.pad_antes, self.pad_desp = diag, pad_antes, pad - pad_antes
        # --- filtro de Fourier (rampa), igual que skimage._get_fourier_filter ---
        size = max(64, int(2 ** np.ceil(np.log2(2 * diag))))
        self.size = size
        n = np.concatenate((np.arange(1, size / 2 + 1, 2, dtype=int),
                            np.arange(size / 2 - 1, 0, -2, dtype=int)))
        f = np.zeros(size)
        f[0] = 0.25
        f[1::2] = -1 / (np.pi * n) ** 2
        self.filtro = torch.tensor(2 * np.real(np.fft.fft(f)), dtype=torch.float32, device=device)
        # --- índices de retroproyección con interpolación lineal (np.interp, left=right=0) ---
        out = n_det
        radius = out // 2
        xpr, ypr = np.mgrid[:out, :out] - radius
        ang = np.deg2rad(theta)
        t = ypr[..., None] * np.cos(ang) - xpr[..., None] * np.sin(ang)     # [out, out, A]
        pos = t + diag // 2                                                  # x[0] = -(diag//2)
        valido = (pos >= 0) & (pos <= diag - 1)
        piso = np.floor(pos)
        i0 = np.clip(piso, 0, diag - 1).astype(np.int64)
        i1 = np.clip(i0 + 1, 0, diag - 1)
        w = np.where(valido, pos - piso, 0.0)
        P = out * out
        self.i0 = torch.from_numpy(i0.reshape(P, -1)).to(device)
        self.i1 = torch.from_numpy(i1.reshape(P, -1)).to(device)
        self.w = torch.from_numpy(w.reshape(P, -1)).float().to(device)
        self.valido = torch.from_numpy(valido.reshape(P, -1)).float().to(device)
        self.ang_idx = torch.arange(len(theta), device=device)[None, :]
        self.circulo = torch.from_numpy(((xpr ** 2 + ypr ** 2) <= radius ** 2).reshape(P)).float().to(device)
        self.factor = np.pi / (2 * len(theta))

    @torch.no_grad()
    def __call__(self, y, chunk=16):
        """y: [B, 128, 180] (detector, ángulo) -> [B, 128, 128] (misma convención que skimage)."""
        B = y.shape[0]
        yp = F.pad(y, (0, 0, self.pad_antes, self.pad_desp))
        yp = F.pad(yp, (0, 0, 0, self.size - self.diag))
        r = torch.fft.ifft(torch.fft.fft(yp, dim=1) * self.filtro[None, :, None], dim=1).real
        r = r[:, :self.diag, :]
        salidas = []
        for s in range(0, B, chunk):
            rr = r[s:s + chunk]
            v0 = rr[:, self.i0, self.ang_idx]
            v1 = rr[:, self.i1, self.ang_idx]
            salidas.append((((1 - self.w) * v0 + self.w * v1) * self.valido).sum(-1))
        rec = torch.cat(salidas) * self.circulo
        return rec.view(B, self.n_det, self.n_det) * self.factor


# ------------------------------- DATOS EN GPU -----------------------------
class DatosGPU:
    def __init__(self, imgs, sinos, scale, device):
        self.dev = device
        self.scale = scale
        self.imgs = torch.from_numpy(imgs).to(device)
        self.sinos = torch.from_numpy(sinos).to(device)
        self.n = len(imgs)
        self.stot = self.sinos.sum((1, 2))
        self.mask = torch.from_numpy(U.mascara()).float().to(device)
        self.fbp = FBPGPU(device)

    def _fabricar(self, idx, frac, gen=None):
        k = (U.N_FULL * frac) / self.stot[idx]                                  # [B]
        y = torch.poisson(self.sinos[idx] * k[:, None, None], generator=gen)
        f = self.fbp(y) / k[:, None, None]                                      # Bq/mL
        x0 = f * self.mask / self.scale
        x1 = ((torch.log10(frac) + 1.5) / 0.5)[:, None, None].expand_as(x0)
        x = torch.stack([x0, x1], 1)
        t = (self.imgs[idx] * self.mask / self.scale)[:, None]
        m = self.mask[None, None].expand(len(idx), 1, -1, -1)
        return x, t, m, k, frac

    def lote_train(self, idx):
        """idx: tensor de índices de cortes. Dosis y ruido NUEVOS en cada llamada."""
        B = len(idx)
        u = torch.rand(B, device=self.dev)
        frac = 10 ** (U.LOG10_FRAC_MIN + (U.LOG10_FRAC_MAX - U.LOG10_FRAC_MIN) * u)
        return self._fabricar(idx.to(self.dev), frac)

    @torch.no_grad()
    def preparar_val(self, bloque=64):
        """Ruido FIJO: j = nivel * n + corte. Se calcula una sola vez y queda en la GPU."""
        g = torch.Generator(device=self.dev)
        g.manual_seed(U.SEED_VAL)
        x0s, ks = [], []
        for frac_n in U.NIVELES_VAL:
            for s in range(0, self.n, bloque):
                idx = torch.arange(s, min(s + bloque, self.n), device=self.dev)
                frac = torch.full((len(idx),), frac_n, device=self.dev)
                x, _, _, k, _ = self._fabricar(idx, frac, gen=g)
                x0s.append(x[:, 0]); ks.append(k)
        self.val_x0 = torch.cat(x0s)
        self.val_k = torch.cat(ks)
        self.val_frac = torch.tensor(U.NIVELES_VAL, device=self.dev).repeat_interleave(self.n)

    def iterar_val(self, batch_size=64):
        """Rinde (x, objetivo, máscara, k, frac, nivel) sobre las n*3 muestras de validación."""
        N = self.n * len(U.NIVELES_VAL)
        for s in range(0, N, batch_size):
            j = torch.arange(s, min(s + batch_size, N), device=self.dev)
            i = j % self.n
            x0 = self.val_x0[j]
            frac = self.val_frac[j]
            x1 = ((torch.log10(frac) + 1.5) / 0.5)[:, None, None].expand_as(x0)
            t = (self.imgs[i] * self.mask / self.scale)[:, None]
            m = self.mask[None, None].expand(len(j), 1, -1, -1)
            yield torch.stack([x0, x1], 1), t, m, self.val_k[j], frac, j // self.n


def crear_datos_gpu(div, scale, device, max_pacientes=None):
    itr, str_, ptr = U.cargar_grupo(div, 'entrenamiento', max_pacientes)
    iva, sva, pva = U.cargar_grupo(div, 'validacion', max_pacientes)
    assert not (set(ptr) & set(pva)), 'FUGA: hay pacientes en entrenamiento y validación'
    tr = DatosGPU(itr, str_, scale, device)
    va = DatosGPU(iva, sva, scale, device)
    va.preparar_val()
    return tr, va, ptr, pva


# ------------------------------ VERIFICACIÓN -----------------------------
def sync(dev):
    if dev.type == 'cuda':
        torch.cuda.synchronize()

def verificar(max_pacientes=None, batch=32):
    from skimage.transform import iradon
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Dispositivo:', dev, '(si dice cpu, activa la GPU: Entorno de ejecución > Cambiar tipo)')
    os.makedirs(U.OUT_DIR, exist_ok=True)
    div = pd.read_csv(U.DIVISION_CSV)
    scale = U.obtener_scale(div)
    t0 = time.time()
    tr, va, ptr, pva = crear_datos_gpu(div, scale, dev, max_pacientes)
    print(f'SCALE = {scale:.1f} | carga + ruido fijo de validación: {time.time()-t0:.0f} s | '
          f'entrenamiento {tr.n} cortes ({len(set(ptr))} pac.) | validación {va.n} cortes '
          f'({len(set(pva))} pac.) x 3 dosis | pacientes compartidos: {len(set(ptr) & set(pva))}')

    # 1) FBP torch vs skimage sobre el MISMO sinograma ruidoso
    rng = np.random.default_rng(0)
    difs, difs_limpio = [], []
    for i in rng.choice(tr.n, size=min(10, tr.n), replace=False):
        sino = tr.sinos[i].cpu().numpy().astype(np.float64)
        k = 2e5 / sino.sum()
        y = rng.poisson(sino * k).astype(np.float32)
        ref = iradon(y.astype(np.float64), theta=U.THETA, circle=True, filter_name='ramp')
        mio = tr.fbp(torch.from_numpy(y)[None].to(dev))[0].cpu().numpy()
        difs.append(np.abs(mio - ref).max() / np.abs(ref).max())
        ref_l = iradon(sino, theta=U.THETA, circle=True, filter_name='ramp')
        mio_l = tr.fbp(torch.from_numpy(sino.astype(np.float32))[None].to(dev))[0].cpu().numpy()
        difs_limpio.append(np.abs(mio_l - ref_l).max() / np.abs(ref_l).max())
    print(f'\nFBP torch vs skimage (diferencia máxima / máximo de la imagen): '
          f'ruidoso {max(difs):.1e}, limpio {max(difs_limpio):.1e}   (esperado < 1e-4)')

    # 2) Poisson: media y varianza deben coincidir
    lam = tr.sinos[:8] * (1e6 / tr.stot[:8])[:, None, None]
    lam = lam.repeat(20, 1, 1)
    y = torch.poisson(lam)
    print(f'Poisson torch: media(y)/media(lambda) = {(y.mean()/lam.mean()).item():.4f}, '
          f'media((y-lambda)^2)/media(lambda) = {(((y-lam)**2).mean()/lam.mean()).item():.3f}   '
          f'(esperado ~1 y ~1: la varianza de Poisson es igual a su media)')

    # 3) reproducibilidad del ruido fijo de validación
    x_a = va.val_x0.clone()
    va.preparar_val()
    print('Ruido de validación idéntico al recalcularlo:', bool(torch.equal(x_a, va.val_x0)),
          '(debe ser True)')
    # y que el de entrenamiento cambia
    idx = torch.arange(4)
    a, b = tr.lote_train(idx)[0], tr.lote_train(idx)[0]
    print('Dos lotes de entrenamiento con los mismos cortes son iguales:', bool(torch.equal(a, b)),
          '(debe ser False)')

    # 4) estadísticas por dosis (validación)
    print('\nEstadísticas dentro de la máscara (normalizado por SCALE):')
    m = tr.mask.bool().cpu().numpy()
    for n, nom in enumerate(['1/10', '1/50', '1/100']):
        xs = va.val_x0[n * va.n:(n + 1) * va.n].cpu().numpy()[:, m]
        ts = (va.imgs * va.mask / va.scale).cpu().numpy()[:, m]
        print(f'  dosis {nom}: entrada p0.1/p50/p99.9 = {np.percentile(xs,0.1):.2f} / '
              f'{np.percentile(xs,50):.2f} / {np.percentile(xs,99.9):.2f} | objetivo máx = {ts.max():.2f}')

    # 5) velocidad
    for _ in range(3):
        tr.lote_train(torch.randint(0, tr.n, (batch,)))
    sync(dev); t0 = time.time(); R = 20
    for _ in range(R):
        tr.lote_train(torch.randint(0, tr.n, (batch,)))
    sync(dev)
    seg = (time.time() - t0) / R
    print(f'\n~{seg:.3f} s por lote de {batch} -> ~{seg * tr.n / batch:.0f} s por época de datos '
          f'(antes con CPU: ~4,9 min = 294 s)')

    # 6) imagen de control
    idx = torch.from_numpy(rng.choice(tr.n, size=4, replace=False))
    fig, ax = plt.subplots(4, 4, figsize=(9, 9))
    for r, i in enumerate(idx):
        ax[r, 0].imshow((tr.imgs[i] * tr.mask / scale).cpu(), cmap='gray', vmin=0, vmax=1)
        if r == 0:
            ax[r, 0].set_title('objetivo')
        for c, frac_n in enumerate(U.NIVELES_VAL, start=1):
            x, *_ = tr._fabricar(torch.tensor([int(i)], device=dev),
                                 torch.tensor([frac_n], device=dev))
            ax[r, c].imshow(x[0, 0].cpu(), cmap='gray', vmin=0, vmax=1)
            if r == 0:
                ax[r, c].set_title(f'entrada {["1/10","1/50","1/100"][c-1]}')
        for a_ in ax[r]:
            a_.axis('off')
    plt.tight_layout()
    ruta = os.path.join(U.OUT_DIR, 'control_datos_gpu.png')
    plt.savefig(ruta, dpi=120); plt.close(fig)
    print('Imagen de control guardada en', ruta)


if __name__ == '__main__':
    verificar()
