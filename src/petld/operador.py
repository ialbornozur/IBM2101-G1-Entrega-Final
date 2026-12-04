"""
operador.py  -  Matriz del sistema A (dispersa) construida con skimage, y su proyector en GPU
=============================================================================================
Idea: radon(x, theta, circle=True) es LINEAL en x. Proyectando cada píxel de la máscara por
separado (imagen con un solo 1) se obtiene cada columna de A. Con A en forma de matriz dispersa:

    A x   =  radon(x)   (idéntico al proyector de skimage que generó los sinogramas)
    A^T y =  la transpuesta EXACTA de A   (el adjunto verdadero, no el iradon sin filtro,
                                           que difiere ~0.7 % y por un factor pi/(2*180))

Con el adjunto exacto ML-EM y MAP-EM tienen garantía de monotonía (la verosimilitud / el
objetivo MAP no decrecen). Orden de los bins del sinograma: (detector, ángulo), como `sino`.

Uso (Colab, una sola vez; tarda unos 5-10 min y queda guardado en Drive):
    !python operador.py
"""
import os, time
import numpy as np
import scipy.sparse as sp
import torch
from multiprocessing import Pool
from skimage.transform import radon, iradon

N, NA = 128, 180
THETA = np.arange(NA, dtype=float)
from . import config as C
RUTA_A = C.RUTA_A


def mascara_nominal():
    """Píxeles cubiertos por el proyector (misma máscara de la línea base)."""
    return iradon(np.ones((N, NA)), theta=THETA, circle=True, filter_name=None) > 0


def _columna(p):
    e = np.zeros(N * N)
    e[p] = 1.0
    s = radon(e.reshape(N, N), theta=THETA, circle=True).ravel()      # índice = detector*180 + ángulo
    nz = np.flatnonzero(np.abs(s) > 1e-9)
    return p, nz, s[nz]


def construir_A(ruta=RUTA_A, n_proc=None):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    pix = np.flatnonzero(mascara_nominal().ravel())
    print(f'Construyendo A: {len(pix)} columnas (píxeles de la máscara)...')
    t0 = time.time()
    filas, cols, vals = [], [], []
    with Pool(n_proc or os.cpu_count()) as pool:
        for i, (p, nz, v) in enumerate(pool.imap(_columna, pix, chunksize=64), start=1):
            filas.append(nz); cols.append(np.full(len(nz), p)); vals.append(v)
            if i % 2000 == 0:
                print(f'  {i}/{len(pix)} ({(time.time()-t0)/60:.1f} min)')
    A = sp.csc_matrix((np.concatenate(vals).astype(np.float32),
                       (np.concatenate(filas), np.concatenate(cols))), shape=(N * NA, N * N)).tocsr()
    sp.save_npz(ruta, A)
    print(f'A guardada en {ruta}: {A.nnz/1e6:.1f} M entradas no nulas, {(time.time()-t0)/60:.1f} min')
    return A


class ProyectorGPU:
    """Operadores sobre lotes: fwd(x) con x [B,128,128] -> [B,128,180];  adj(y) con y [B,128,180] -> [B,128,128]."""

    def __init__(self, device, ruta=RUTA_A):
        self.dev = device
        if not os.path.exists(ruta):
            print('No existe', ruta, '-> se construye (unos minutos, una sola vez)')
            construir_A(ruta)
        A = sp.load_npz(ruta).tocsr().astype(np.float32)
        AT = A.T.tocsr()

        def a_torch(M):
            return torch.sparse_csr_tensor(torch.from_numpy(M.indptr).long(),
                                           torch.from_numpy(M.indices).long(),
                                           torch.from_numpy(M.data), size=M.shape).to(device)
        self.A, self.AT = a_torch(A), a_torch(AT)
        self.sens = self.adj(torch.ones(1, N, NA, device=device))[0]       # A^T 1
        self.mask = self.sens > 0

    def fwd(self, x):
        B = x.shape[0]
        Y = torch.sparse.mm(self.A, x.reshape(B, N * N).t().contiguous())
        return Y.t().reshape(B, N, NA)

    def adj(self, y):
        B = y.shape[0]
        X = torch.sparse.mm(self.AT, y.reshape(B, N * NA).t().contiguous())
        return X.t().reshape(B, N, N)


def verificar(ruta=RUTA_A):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if not os.path.exists(ruta):
        construir_A(ruta)
    P = ProyectorGPU(dev, ruta)
    print(f'\nDispositivo: {dev}')
    m_nom = mascara_nominal()
    print('Máscara A^T1 > 0 idéntica a la nominal:', bool((P.mask.cpu().numpy() == m_nom).all()))

    rng = np.random.default_rng(0)
    # 1) A x == radon(x) de skimage (imágenes aleatorias suaves dentro de la máscara)
    errs = []
    for _ in range(5):
        x = rng.random((N, N)) * m_nom
        ref = radon(x, theta=THETA, circle=True)
        mio = P.fwd(torch.from_numpy(x).float()[None].to(dev))[0].cpu().numpy()
        errs.append(np.abs(mio - ref).max() / np.abs(ref).max())
    print(f'A x vs radon de skimage: error relativo máximo = {max(errs):.1e}   (esperado < 1e-5)')

    # 2) adjunto exacto: <A x, y> == <x, A^T y>
    x = torch.from_numpy(rng.random((4, N, N)) * m_nom).double().to(dev)
    y = torch.from_numpy(rng.random((4, N, NA))).double().to(dev)
    lado1 = (P.fwd(x.float()).double() * y).sum().item()
    lado2 = (x * P.adj(y.float()).double()).sum().item()
    print(f'Adjunto: <Ax,y> = {lado1:.6e}, <x,A^T y> = {lado2:.6e}, '
          f'diferencia relativa = {abs(lado1-lado2)/abs(lado1):.1e}   (esperado ~1e-6; con iradon era ~0.7 %)')

    # 3) relación con el Aᵀ antiguo (iradon sin filtro): debería ser ~2*180/pi
    yy = rng.random((N, NA))
    viejo = iradon(yy, theta=THETA, circle=True, filter_name=None)
    nuevo = P.adj(torch.from_numpy(yy).float()[None].to(dev))[0].cpu().numpy()
    r = nuevo[m_nom].sum() / viejo[m_nom].sum()
    print(f'A^T exacto / iradon sin filtro (suma en la máscara) = {r:.2f}   (2*180/pi = {2*180/np.pi:.2f})')


if __name__ == '__main__':
    verificar()
