import torch
import torch.nn as nn
from functools import partial
import torch.nn.functional as F

class ResidualUnit(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        Default_Conv2d = partial(
            nn.Conv2d, kernel_size=3, stride=1, padding=1 ,bias=False
        )
        self.main_layers = nn.Sequential(
            Default_Conv2d(in_channels, out_channels, stride=stride),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            Default_Conv2d(out_channels, out_channels),
            nn.BatchNorm2d(out_channels)
        )

        if stride > 1:
            self.skip_layer = nn.Sequential(
                Default_Conv2d(in_channels,out_channels, stride=stride, kernel_size=1,padding=0),
                nn.BatchNorm2d(out_channels)
            )
        else :
            self.skip_layer = nn.Identity()

    def forward(self, input):
        return F.relu(self.main_layers(input) + self.skip_layer(input))
    
class ResNet_34(nn.Module):
    def __init__(self):
        super().__init__()

        self.layers = [
            nn.Conv2d(in_channels=3, out_channels=64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        ]
        for filters in [64] * 3 + [128] * 4 + [256] * 6 + [512] * 3:
            stride = 1 if filters == prev_filters else 2
            layers.append(ResidualUnit(prev_filters, filters, stride=stride))
            prev_filters = filters
        layers += [
            nn.AdaptiveAvgPool2d(output_size=1),
            nn.Flatten(),
            nn.LazyLinear(10),
        ]
        self.resnet = nn.Sequential(*layers)
        
    def forward(self, inputs):
        return self.resnet(inputs)