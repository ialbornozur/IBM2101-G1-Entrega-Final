import numpy as np, torch
from skimage.transform import radon
from petld import operador as O
from conftest import _blobs


def test_mascara_igual_a_la_nominal(P):
    assert bool((P.mask.cpu().numpy() == O.mascara_nominal()).all())


def test_A_coincide_con_radon(P, dev):
    """A x debe ser el radon de skimage (el proyector que generó los sinogramas)."""
    m = O.mascara_nominal()
    for im in _blobs(np.random.default_rng(1), 4):
        x = im * m
        ref = radon(x, theta=O.THETA, circle=True)
        mio = P.fwd(torch.from_numpy(x).float()[None].to(dev))[0].cpu().numpy()
        assert np.abs(mio - ref).max() / np.abs(ref).max() < 1e-5


def test_A_es_lineal(P, dev):
    rng = np.random.default_rng(2)
    m = O.mascara_nominal()
    x1 = torch.from_numpy(rng.random((1, 128, 128)) * m).double().to(dev)
    x2 = torch.from_numpy(rng.random((1, 128, 128)) * m).double().to(dev)
    f = lambda x: P.fwd(x.float()).double()
    lhs, rhs = f(2.0 * x1 + 3.0 * x2), 2.0 * f(x1) + 3.0 * f(x2)
    assert ((lhs - rhs).abs().max() / rhs.abs().max()).item() < 1e-5


def test_adjunto_exacto(P, dev):
    """<A x, y> = <x, A^T y>: es lo que garantiza que ML-EM / MAP-EM no empeoren la función objetivo."""
    rng = np.random.default_rng(0)
    m = O.mascara_nominal()
    x = torch.from_numpy(rng.random((4, 128, 128)) * m).double().to(dev)
    y = torch.from_numpy(rng.random((4, 128, 180))).double().to(dev)
    l1 = (P.fwd(x.float()).double() * y).sum().item()
    l2 = (x * P.adj(y.float()).double()).sum().item()
    assert abs(l1 - l2) / abs(l1) < 1e-5
