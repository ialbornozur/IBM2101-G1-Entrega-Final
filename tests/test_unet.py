import torch
from petld.unet import UNet


def test_unet_parametros_y_forma():
    m = UNet()
    assert sum(p.numel() for p in m.parameters()) == 1_926_721
    y = m(torch.randn(2, 2, 128, 128))
    assert y.shape == (2, 1, 128, 128) and bool((y >= 0).all())
