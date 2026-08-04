"""Neural operator architectures for the hysteresis surrogate.

Three spectral architectures, each taking a lean input map and returning two
heads in one forward pass:

    saturations         (B, 2, H, W)  sigmoid  -> gas and water saturation
    hysteresis_logits   (B, 5, H, W)           -> 5-class hysteresis state

FNO   Li et al. (2021)   four spectral layers, each with a 1x1 conv skip.
U-FNO Wen et al. (2022)  three spectral layers, each with a U-Net skip branch.
AFNO  Guibas et al. (2022) four residual spectral blocks.

The sigmoid on the saturation head keeps SG, SW in [0, 1] by construction, and
the two-head design ties the categorical hysteresis state to the saturation
regression. The grid stays fixed through the network (no down/upsampling of the
field).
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
    """Standard FNO: four spectral layers with 1x1 conv skips."""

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


class AFNOBlock(nn.Module):
    """Adaptive Fourier Neural Operator block (Guibas et al., 2022).

    Unlike the plain spectral convolution, the token mixing here is a two-layer
    channel MLP applied *in the Fourier domain*, followed by a soft-shrinkage
    that sparsifies the spectrum — that shrinkage is the "adaptive" part, and it
    is what distinguishes AFNO from FNO.

    The MLP acts on the real and imaginary parts jointly (a complex-valued weight
    is equivalent to a real 2x2 block acting on (Re, Im)), with GELU between the
    two layers so the block is genuinely nonlinear. An earlier version of this
    class applied a single linear spectral weight with no activation, which made
    the whole AFNO trunk an affine map and did not implement the mechanism the
    method is named for.
    """

    def __init__(self, dim, modes1, modes2, hidden_ratio=1.0, sparsity=0.01):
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

    def _csoftshrink(self, z):
        """Soft-thresholding: drives small spectral coefficients to exactly zero."""
        return torch.complex(F.softshrink(z.real, self.sparsity),
                             F.softshrink(z.imag, self.sparsity))

    def _mlp(self, block):                       # block: (B, C, m1, m2)
        z = torch.einsum("bcxy,cd->bdxy", block, self.w1) + self.b1[None, :, None, None]
        z = self._cgelu(z)
        z = torch.einsum("bdxy,dc->bcxy", z, self.w2) + self.b2[None, :, None, None]
        return self._csoftshrink(z)

    def forward(self, x):
        residual = x
        _, _, H, W = x.shape
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros_like(x_ft)
        m1, m2 = self.modes1, self.modes2
        out_ft[:, :, :m1, :m2] = self._mlp(x_ft[:, :, :m1, :m2])
        out_ft[:, :, -m1:, :m2] = self._mlp(x_ft[:, :, -m1:, :m2])
        return torch.fft.irfft2(out_ft, s=(H, W)) + residual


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
    """U-FNO: three spectral layers each summed with a 1x1 conv and a U-Net skip."""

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


_MODELS = {"fno": FNO2D,
           "ufno": UFNO2D,
           "afno": AFNO2D}


def build_model(name, in_channels, modes1, modes2, width):
    """Return one architecture by name ('fno' | 'ufno' | 'afno')."""
    return _MODELS[name](modes1, modes2, width, in_channels)
