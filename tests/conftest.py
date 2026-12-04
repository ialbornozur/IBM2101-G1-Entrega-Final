"""Configuración común de las pruebas. Usan datos SINTÉTICOS: no necesitan la base de datos."""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
from petld import operador as O
from petld import ruido_fbp as G


@pytest.fixture(scope='session')
def dev():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@pytest.fixture(scope='session')
def P(dev):
    """Proyector con la matriz A de assets/ (si falta, se construye)."""
    return O.ProyectorGPU(dev)


def _blobs(rng, n=6, tam=128):
    """Imágenes suaves tipo 'cerebro' (gaussianas) dentro del círculo, en Bq/mL ~ 1e4."""
    yy, xx = np.mgrid[:tam, :tam] - tam / 2
    imgs = []
    for _ in range(n):
        im = np.zeros((tam, tam))
        for _ in range(6):
            cx, cy = rng.uniform(-30, 30, 2); s = rng.uniform(6, 18); a = rng.uniform(0.3, 1.0)
            im += a * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s ** 2))
        im += 0.1
        imgs.append(im * 4e4)
    return np.array(imgs, np.float32)


@pytest.fixture(scope='session')
def datos_sinteticos(P, dev):
    """DatosGPU con 6 cortes sintéticos; el sinograma limpio se genera con la propia A (suficiente para probar
    algoritmos y métricas; las pruebas de A contra radon se hacen aparte)."""
    rng = np.random.default_rng(0)
    imgs = _blobs(rng) * P.mask.cpu().numpy()
    with torch.no_grad():
        sinos = P.fwd(torch.from_numpy(imgs).to(dev)).cpu().numpy().astype(np.float32)
    return G.DatosGPU(imgs, sinos, float(imgs.max()), dev)
