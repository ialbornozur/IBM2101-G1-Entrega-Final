import numpy as np, torch
from petld import datos as U


def test_poisson_media_igual_varianza(datos_sinteticos, dev):
    d = datos_sinteticos
    lam = (d.sinos[:4] * (1e6 / d.stot[:4])[:, None, None]).repeat(20, 1, 1)
    y = torch.poisson(lam)
    assert abs((y.mean() / lam.mean()).item() - 1) < 0.01
    assert abs((((y - lam) ** 2).mean() / lam.mean()).item() - 1) < 0.02


def test_total_de_cuentas_de_la_dosis(datos_sinteticos, dev):
    d = datos_sinteticos
    frac = torch.full((len(d.stot),), 1 / 50, device=dev)
    k = (U.N_FULL * frac) / d.stot
    y = torch.poisson(d.sinos * k[:, None, None])
    assert np.allclose(y.sum((1, 2)).cpu().numpy(), U.N_FULL / 50, rtol=0.02)


def test_ruido_de_validacion_reproducible(datos_sinteticos):
    d = datos_sinteticos
    d.preparar_val(); a = d.val_x0.clone()
    d.preparar_val()
    assert torch.equal(a, d.val_x0)


def test_ruido_de_entrenamiento_cambia(datos_sinteticos):
    d = datos_sinteticos
    idx = torch.arange(4)
    assert not torch.equal(d.lote_train(idx)[0], d.lote_train(idx)[0])
