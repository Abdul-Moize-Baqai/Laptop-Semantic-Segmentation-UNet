"""Custom U-Net with configurable depth and channel count."""
from math import gcd
from torch import nn
from torch.nn import functional as F
import torch

class DoubleConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, normalization=False):
        modules = []
        for channels in (in_channels, out_channels):
            modules.append(nn.Conv2d(channels, out_channels, 3, padding=1, bias=not normalization))
            if normalization:
                modules.append(nn.GroupNorm(gcd(8, out_channels), out_channels))
            modules.append(nn.ReLU(inplace=True))
        super().__init__(*modules)

class UNet(nn.Module):
    def __init__(self, base=16, depth=2, normalization=False):
        super().__init__()
        widths=[base*2**i for i in range(depth+1)]
        self.encoders=nn.ModuleList()
        in_channels=3
        for width in widths[:-1]:
            self.encoders.append(DoubleConv(in_channels,width,normalization)); in_channels=width
        self.pool=nn.MaxPool2d(2)
        self.bottleneck=DoubleConv(widths[-2],widths[-1],normalization)
        self.decoders=nn.ModuleList([DoubleConv(widths[i+1]+widths[i],widths[i],normalization) for i in reversed(range(depth))])
        self.output=nn.Conv2d(base,1,1)

    def forward(self,x):
        skips=[]
        for encoder in self.encoders:
            x=encoder(x); skips.append(x); x=self.pool(x)
        x=self.bottleneck(x)
        for decoder,skip in zip(self.decoders,reversed(skips)):
            x=F.interpolate(x,size=skip.shape[-2:],mode='nearest')
            x=decoder(torch.cat((x,skip),dim=1))
        return self.output(x)  # logits; sigmoid gives probabilities
