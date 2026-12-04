import numpy as np, torch
from skimage.transform import iradon
from petld import datos as U


def test_fbp_gpu_igual_a_skimage(datos_sinteticos, dev):
    d = datos_sinteticos
    rng = np.random.default_rng(0)
    for i in range(3):
        sino = d.sinos[i].cpu().numpy().astype(np.float64)
        y = rng.poisson(sino * (2e5 / sino.sum())).astype(np.float32)
        ref = iradon(y.astype(np.float64), theta=U.THETA, circle=True, filter_name='ramp')
        mio = d.fbp(torch.from_numpy(y)[None].to(dev))[0].cpu().numpy()
        assert np.abs(mio - ref).max() / np.abs(ref).max() < 1e-4
