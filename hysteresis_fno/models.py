"""Networks of the paper. Each takes the input channels and returns two outputs:

    saturations  (B, 2, H, W)  sigmoid: gas saturation and trapped-gas saturation
    logits       (B, 5, H, W)  the five hysteresis classes

FNO     Li et al. (2021)     four spectral layers with 1 x 1 convolutions beside them
U-FNO   Wen et al. (2022)    three spectral layers with a convolutional block beside them
AFNO    Guibas et al. (2022) four residual blocks with a shared network in Fourier space
U-Net   convolutional control without a spectral layer
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    """Truncated 2-D spectral convolution (the FNO kernel)."""

    def __init__(self, in_channels, out_channels, modes1, modes2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        self.scale = 1 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat))

    def compl_mul2d(self, inp, weights):
        return torch.einsum("bixy,ioxy->boxy", inp, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-2), x.size(-1) // 2 + 1,
                             dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :self.modes1, :self.modes2] = self.compl_mul2d(
            x_ft[:, :, :self.modes1, :self.modes2], self.weights1)
        out_ft[:, :, -self.modes1:, :self.modes2] = self.compl_mul2d(
            x_ft[:, :, -self.modes1:, :self.modes2], self.weights2)
        return torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))


class FNO2D(nn.Module):
    """FNO: four spectral layers with 1 x 1 convolutions."""

    def __init__(self, modes1, modes2, width, in_channels):
        super().__init__()
        self.width = width
        self.fc0 = nn.Linear(in_channels, width)
        self.conv0 = SpectralConv2d(width, width, modes1, modes2)
        self.conv1 = SpectralConv2d(width, width, modes1, modes2)
        self.conv2 = SpectralConv2d(width, width, modes1, modes2)
        self.conv3 = SpectralConv2d(width, width, modes1, modes2)
        self.w0 = nn.Conv2d(width, width, 1)
        self.w1 = nn.Conv2d(width, width, 1)
        self.w2 = nn.Conv2d(width, width, 1)
        self.w3 = nn.Conv2d(width, width, 1)
        self.fc1 = nn.Linear(width, 128)
        self.fc_saturation = nn.Linear(128, 2)
        self.fc_hysteresis = nn.Linear(128, 5)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = self.fc0(x)
        x = x.permute(0, 3, 1, 2)
        x = F.gelu(self.conv0(x) + self.w0(x))
        x = F.gelu(self.conv1(x) + self.w1(x))
        x = F.gelu(self.conv2(x) + self.w2(x))
        x = self.conv3(x) + self.w3(x)
        x = x.permute(0, 2, 3, 1)
        x = F.gelu(self.fc1(x))
        saturations = torch.sigmoid(self.fc_saturation(x)).permute(0, 3, 1, 2)
        hysteresis_logits = self.fc_hysteresis(x).permute(0, 3, 1, 2)
        return saturations, hysteresis_logits


class FNO2D_Local(nn.Module):
    """FNO with 3 x 3 in place of 1 x 1 convolutions beside the spectral layers (Table S10e)."""

    def __init__(self, modes1, modes2, width, in_channels):
        super().__init__()
        self.width = width
        self.fc0 = nn.Linear(in_channels, width)
        self.convs = nn.ModuleList([SpectralConv2d(width, width, modes1, modes2)
                                    for _ in range(4)])
        self.ws = nn.ModuleList([nn.Conv2d(width, width, 3, padding=1)
                                 for _ in range(4)])
        self.fc1 = nn.Linear(width, 128)
        self.fc_saturation = nn.Linear(128, 2)
        self.fc_hysteresis = nn.Linear(128, 5)

    def forward(self, x):
        x = self.fc0(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        for i, (c, w) in enumerate(zip(self.convs, self.ws)):
            x = c(x) + w(x)
            if i < 3:
                x = F.gelu(x)
        x = F.gelu(self.fc1(x.permute(0, 2, 3, 1)))
        return (torch.sigmoid(self.fc_saturation(x)).permute(0, 3, 1, 2),
                self.fc_hysteresis(x).permute(0, 3, 1, 2))


class AFNOBlock(nn.Module):
    """One AFNO block.

    A two-layer complex network acts on the retained Fourier coefficients and is shared by all
    modes. Soft shrinkage then sets small coefficients to zero; the threshold is `sparsity`
    times the mean coefficient magnitude of each sample.
    """

    def __init__(self, dim, modes1, modes2, hidden_ratio=1.0, sparsity=0.5):
        super().__init__()
        self.modes1, self.modes2 = modes1, modes2
        self.sparsity = sparsity
        hidden = max(1, int(dim * hidden_ratio))
        scale = 1.0 / dim
        self.w1 = nn.Parameter(scale * torch.rand(dim, hidden, dtype=torch.cfloat))
        self.b1 = nn.Parameter(torch.zeros(hidden, dtype=torch.cfloat))
        self.w2 = nn.Parameter(scale * torch.rand(hidden, dim, dtype=torch.cfloat))
        self.b2 = nn.Parameter(torch.zeros(dim, dtype=torch.cfloat))

    @staticmethod
    def _cgelu(z):
        """GELU applied to the real and imaginary parts separately."""
        return torch.complex(F.gelu(z.real), F.gelu(z.imag))

    def _shrink(self, z):
        dims = tuple(range(1, z.ndim))
        thr = self.sparsity * z.abs().mean(dim=dims, keepdim=True).clamp_min(1e-12)
        cut = lambda x: torch.sign(x) * (x.abs() - thr).clamp_min(0.0)
        return torch.complex(cut(z.real), cut(z.imag))

    def _mlp(self, block):                       # block: (B, C, m1, m2)
        z = torch.einsum("bcxy,cd->bdxy", block, self.w1) + self.b1[None, :, None, None]
        z = self._cgelu(z)
        z = torch.einsum("bdxy,dc->bcxy", z, self.w2) + self.b2[None, :, None, None]
        return self._shrink(z)

    def forward(self, x):
        residual = x
        _, _, H, W = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")
        out_ft = torch.zeros_like(x_ft)
        m1, m2 = self.modes1, self.modes2
        out_ft[:, :, :m1, :m2] = self._mlp(x_ft[:, :, :m1, :m2])
        out_ft[:, :, -m1:, :m2] = self._mlp(x_ft[:, :, -m1:, :m2])
        return torch.fft.irfft2(out_ft, s=(H, W), norm="ortho") + residual


class AFNO2D(nn.Module):
    """Adaptive FNO: four residual spectral blocks."""

    def __init__(self, modes1, modes2, width, in_channels):
        super().__init__()
        self.fc0 = nn.Linear(in_channels, width)
        self.afno_layers = nn.ModuleList([AFNOBlock(width, modes1, modes2) for _ in range(4)])
        self.fc1 = nn.Linear(width, 128)
        self.fc_saturation = nn.Linear(128, 2)
        self.fc_hysteresis = nn.Linear(128, 5)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = self.fc0(x)
        x = x.permute(0, 3, 1, 2)
        for i, afno in enumerate(self.afno_layers):
            x = afno(x)
            if i < len(self.afno_layers) - 1:
                x = F.gelu(x)          # nonlinearity BETWEEN blocks
        x = x.permute(0, 2, 3, 1)
        x = F.gelu(self.fc1(x))
        saturations = torch.sigmoid(self.fc_saturation(x)).permute(0, 3, 1, 2)
        hysteresis_logits = self.fc_hysteresis(x).permute(0, 3, 1, 2)
        return saturations, hysteresis_logits


class UNet_Block(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        out = F.gelu(self.bn1(self.conv1(x)))
        out = F.gelu(self.bn2(self.conv2(out)))
        return out + x


class UFNO2D(nn.Module):
    """U-FNO: three spectral layers, each with a 1 x 1 convolution and a convolutional block."""

    def __init__(self, modes1, modes2, width, in_channels):
        super().__init__()
        self.fc0 = nn.Linear(in_channels, width)
        self.conv0 = SpectralConv2d(width, width, modes1, modes2)
        self.conv1 = SpectralConv2d(width, width, modes1, modes2)
        self.conv2 = SpectralConv2d(width, width, modes1, modes2)
        self.w0 = nn.Conv2d(width, width, 1)
        self.w1 = nn.Conv2d(width, width, 1)
        self.w2 = nn.Conv2d(width, width, 1)
        self.unet0 = UNet_Block(width)
        self.unet1 = UNet_Block(width)
        self.unet2 = UNet_Block(width)
        self.fc1 = nn.Linear(width, 128)
        self.fc_saturation = nn.Linear(128, 2)
        self.fc_hysteresis = nn.Linear(128, 5)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = self.fc0(x)
        x = x.permute(0, 3, 1, 2)
        x = F.gelu(self.conv0(x) + self.w0(x) + self.unet0(x))
        x = F.gelu(self.conv1(x) + self.w1(x) + self.unet1(x))
        x = F.gelu(self.conv2(x) + self.w2(x) + self.unet2(x))
        x = x.permute(0, 2, 3, 1)
        x = F.gelu(self.fc1(x))
        saturations = torch.sigmoid(self.fc_saturation(x)).permute(0, 3, 1, 2)
        hysteresis_logits = self.fc_hysteresis(x).permute(0, 3, 1, 2)
        return saturations, hysteresis_logits


class UNet2D(nn.Module):
    """Convolutional encoder and decoder with two levels, the control without a spectral layer.

    `modes1` and `modes2` are accepted and not used, so all networks are built the same way.
    """

    def __init__(self, modes1, modes2, width, in_channels):
        super().__init__()
        w1, w2, w3 = width, 2 * width, 4 * width
        self.stem = nn.Sequential(nn.Conv2d(in_channels, w1, 3, padding=1),
                                  nn.GELU(), UNet_Block(w1))
        self.down1 = nn.Sequential(nn.Conv2d(w1, w2, 3, stride=2, padding=1),
                                   nn.GELU(), UNet_Block(w2))
        self.down2 = nn.Sequential(nn.Conv2d(w2, w3, 3, stride=2, padding=1),
                                   nn.GELU(), UNet_Block(w3))
        self.up2 = nn.Conv2d(w3, w2, 3, padding=1)
        self.dec2 = nn.Sequential(nn.Conv2d(2 * w2, w2, 3, padding=1),
                                  nn.GELU(), UNet_Block(w2))
        self.up1 = nn.Conv2d(w2, w1, 3, padding=1)
        self.dec1 = nn.Sequential(nn.Conv2d(2 * w1, w1, 3, padding=1),
                                  nn.GELU(), UNet_Block(w1))
        self.fc1 = nn.Linear(w1, 128)
        self.fc_saturation = nn.Linear(128, 2)
        self.fc_hysteresis = nn.Linear(128, 5)

    def forward(self, x):
        e1 = self.stem(x)
        e2 = self.down1(e1)
        e3 = self.down2(e2)
        d2 = self.up2(F.interpolate(e3, size=e2.shape[-2:], mode="nearest"))
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(F.interpolate(d2, size=e1.shape[-2:], mode="nearest"))
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        h = F.gelu(self.fc1(d1.permute(0, 2, 3, 1)))
        saturations = torch.sigmoid(self.fc_saturation(h)).permute(0, 3, 1, 2)
        hysteresis_logits = self.fc_hysteresis(h).permute(0, 3, 1, 2)
        return saturations, hysteresis_logits


NETWORKS = {"fno": FNO2D, "ufno": UFNO2D, "afno": AFNO2D, "unet": UNet2D, "fnoloc": FNO2D_Local}


def build(name, modes1, modes2, width, in_channels):
    return NETWORKS[name](modes1, modes2, width, in_channels)
