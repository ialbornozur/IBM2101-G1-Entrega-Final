"""ML-EM y MAP-EM: la función objetivo no decrece (adjunto exacto) y los casos límite de lambda."""
import torch
from petld import datos as U
from petld import recon as R


def _ruido(P, d, dev, frac_n=1 / 50, n=4):
    idx = torch.arange(n, device=dev)
    frac = torch.full((n,), frac_n, device=dev)
    k = (U.N_FULL * frac) / d.stot[idx]
    g = torch.Generator(device=dev); g.manual_seed(1)
    y = torch.poisson(d.sinos[idx] * k[:, None, None], generator=g)
    prior = d.imgs[idx] * k[:, None, None] * P.mask          # prior "ideal" en cuentas
    return y, prior


def _no_decrece(ph):
    dif = ph[1:] - ph[:-1]
    return bool((dif >= -1e-5 * (ph[-1] - ph[0]).abs()).all())


@torch.no_grad()
def test_mlem_no_decrece_la_verosimilitud(P, datos_sinteticos, dev):
    y, _ = _ruido(P, datos_sinteticos, dev)
    ph = torch.stack([R.phi_map(P, x, y) for x in R.mlem(P, y, 30)])
    assert _no_decrece(ph)


@torch.no_grad()
def test_mapem_no_decrece_el_objetivo(P, datos_sinteticos, dev):
    y, prior = _ruido(P, datos_sinteticos, dev)
    for p in (prior, prior * 1.4):                          # prior ideal y prior equivocado
        for lam in (0.1, 1.0, 10.0):
            b = R.beta_desde_lambda(P, p, lam)
            ph = torch.stack([R.phi_map(P, x, y, p=p, beta=b) for x in R.mapem(P, y, p, b, 30)])
            assert _no_decrece(ph), (lam,)


@torch.no_grad()
def test_lambda_cero_es_mlem_y_lambda_infinito_es_el_prior(P, datos_sinteticos, dev):
    y, prior = _ruido(P, datos_sinteticos, dev)
    p = prior * 1.4
    x_ml = list(R.mlem(P, y, 30))[-1]
    x_0 = list(R.mapem(P, y, p, R.beta_desde_lambda(P, p, 1e-9), 30))[-1]
    assert ((x_0 - x_ml).norm() / x_ml.norm()).item() < 1e-4
    x_inf = list(R.mapem(P, y, p, R.beta_desde_lambda(P, p, 1e6), 30))[-1]
    assert ((x_inf - p * P.mask).norm() / p.norm()).item() < 1e-3


@torch.no_grad()
def test_positividad(P, datos_sinteticos, dev):
    y, prior = _ruido(P, datos_sinteticos, dev)
    assert (list(R.mlem(P, y, 10))[-1] >= 0).all()
    b = R.beta_desde_lambda(P, prior, 1.0)
    assert (list(R.mapem(P, y, prior, b, 10))[-1] >= 0).all()
