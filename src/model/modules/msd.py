import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import Sequential
from torch.nn.utils import spectral_norm, weight_norm

LEAKY_RELU_COEF = 0.05


class SubDiscriminator(nn.Module):
    def __init__(self, norm=weight_norm):
        super().__init__()

        self.blocks = nn.ModuleList(
            [
                Sequential(
                    norm(nn.Conv1d(1, 16, 15, 1, padding=7)),
                    nn.LeakyReLU(LEAKY_RELU_COEF),
                ),
                Sequential(
                    norm(nn.Conv1d(16, 64, 41, 4, groups=4, padding=20)),
                    nn.LeakyReLU(LEAKY_RELU_COEF),
                ),
                Sequential(
                    norm(nn.Conv1d(64, 256, 41, 4, groups=16, padding=20)),
                    nn.LeakyReLU(LEAKY_RELU_COEF),
                ),
                Sequential(
                    norm(nn.Conv1d(256, 1024, 41, 4, groups=64, padding=20)),
                    nn.LeakyReLU(LEAKY_RELU_COEF),
                ),
                # Sequential(
                #     norm(nn.Conv1d(1024, 1024, 41, 1, groups=256, padding=20)),
                #     nn.LeakyReLU(LEAKY_RELU_COEF),
                # ),
                # Sequential(
                #     norm(nn.Conv1d(1024, 1024, 5, 1, padding=2)),
                #     nn.LeakyReLU(LEAKY_RELU_COEF),
                # ),
                norm(nn.Conv1d(1024, 1, 3, 1, padding=1)),
            ]
        )

    def forward(self, x: torch.Tensor):
        """
        x : tensor of shape (B, 1, time)
        """

        feature_maps = []

        for block in self.blocks:
            x = block(x)
            feature_maps.append(x)

        return x, feature_maps


class MSD(nn.Module):
    def __init__(self):
        super().__init__()

        self.sub_discriminators = nn.ModuleList(
            [
                SubDiscriminator(norm=spectral_norm),
                SubDiscriminator(),
                SubDiscriminator(),
            ]
        )

        self.pools = nn.ModuleList(
            [nn.AvgPool1d(4, 2, padding=2), nn.AvgPool1d(4, 2, padding=2)]
        )

    def forward(
        self, audio: torch.Tensor, pred_audio: torch.Tensor, **batch
    ) -> torch.Tensor:
        """
        audio : tensor of shape (B, 1, T)
        pred_audio : tensor of shape (B, 1, T)
        """

        target_feature_maps = []
        pred_feature_maps = []

        target_disc_outputs = []
        pred_disc_outputs = []

        for i in range(len(self.sub_discriminators)):
            if i != 0:
                audio = self.pools[i - 1](audio)
                pred_audio = self.pools[i - 1](pred_audio)

            disc = self.sub_discriminators[i]

            target_output, target_fmap = disc(audio)
            pred_output, pred_fmap = disc(pred_audio)

            target_feature_maps.append(target_fmap)
            pred_feature_maps.append(pred_fmap)

            target_disc_outputs.append(target_output)
            pred_disc_outputs.append(pred_output)

        return dict(
            tso=target_disc_outputs,
            pso=pred_disc_outputs,
            ts_fmaps=target_feature_maps,
            ps_fmaps=pred_feature_maps,
        )
