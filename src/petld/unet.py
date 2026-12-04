"""
unet.py  -  Arquitectura de la U-Net 2D (prior anatómico p del MAP-EM)
======================================================================
U-Net de 4 niveles (128 > 64 > 32 > 16), canales 32-64-128-256, GroupNorm + SiLU,
2 canales de entrada (FBP normalizada y dosis codificada), 1 de salida no negativa (softplus beta=20).
1.926.721 parámetros.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = 32


def bloque(ci, co):
    return nn.Sequential(
        nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.GroupNorm(8, co), nn.SiLU(),
        nn.Conv2d(co, co, 3, padding=1, bias=False), nn.GroupNorm(8, co), nn.SiLU())


class UNet(nn.Module):
    def __init__(self, c_in=2, base=BASE):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.e1, self.e2, self.e3 = bloque(c_in, c[0]), bloque(c[0], c[1]), bloque(c[1], c[2])
        self.b = bloque(c[2], c[3])
        self.u3, self.d3 = nn.ConvTranspose2d(c[3], c[2], 2, stride=2), bloque(c[3], c[2])
        self.u2, self.d2 = nn.ConvTranspose2d(c[2], c[1], 2, stride=2), bloque(c[2], c[1])
        self.u1, self.d1 = nn.ConvTranspose2d(c[1], c[0], 2, stride=2), bloque(c[1], c[0])
        self.out = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        b = self.b(F.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([self.u3(b), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return F.softplus(self.out(d1), beta=20)      # ~ReLU suave: no negativa
