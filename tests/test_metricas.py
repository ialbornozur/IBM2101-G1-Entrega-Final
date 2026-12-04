import numpy as np, torch
from skimage.metrics import structural_similarity as ssim_sk
from petld import recon as R


def test_ssim_gpu_igual_a_skimage(P, datos_sinteticos, dev):
    d = datos_sinteticos
    rng = np.random.default_rng(0)
    m = P.mask.cpu().numpy()
    for i in range(4):
        ref = (d.imgs[i] * d.mask).cpu().numpy().astype(np.float64)
        a = ref + rng.normal(0, 0.05 * ref.max(), ref.shape) * m
        _, mapa = ssim_sk(ref, a, data_range=d.scale, full=True)
        s = R.ssim_mask(torch.from_numpy(ref).float()[None].to(dev), torch.from_numpy(a).float()[None].to(dev),
                        P.mask, d.scale).item()
        assert abs(mapa[m].mean() - s) < 1e-4


def test_nrmse_casos_conocidos(P, dev):
    m = P.mask
    ref = torch.ones(1, 128, 128, device=dev) * m
    assert R.nrmse_mask(ref, ref, m).item() == 0
    assert abs(R.nrmse_mask(ref, torch.zeros_like(ref), m).item() - 1) < 1e-6        # imagen nula: error = 1
    assert abs(R.nrmse_mask(ref, 1.1 * ref, m).item() - 0.1) < 1e-5
