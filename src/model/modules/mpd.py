import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import Sequential
from torch.nn.utils import spectral_norm, weight_norm

LEAKY_RELU_COEF = 0.05


class SubDiscriminator(nn.Module):
    def __init__(self, period):
        super().__init__()
        self.period = period

        self.blocks = nn.ModuleList(
            [
                Sequential(
                    weight_norm(nn.Conv2d(1, 64, (5, 1), (3, 1))),
                    nn.LeakyReLU(LEAKY_RELU_COEF),
                ),
                Sequential(
                    weight_norm(nn.Conv2d(64, 128, (5, 1), (3, 1))),
                    nn.LeakyReLU(LEAKY_RELU_COEF),
                ),
                Sequential(
                    weight_norm(nn.Conv2d(128, 256, (5, 1), (3, 1))),
                    nn.LeakyReLU(LEAKY_RELU_COEF),
                ),
                Sequential(
                    weight_norm(nn.Conv2d(256, 512, (5, 1), (3, 1))),
                    nn.LeakyReLU(LEAKY_RELU_COEF),
                ),
                Sequential(
                    weight_norm(nn.Conv2d(512, 1024, (5, 1), padding="same")),
                    nn.LeakyReLU(LEAKY_RELU_COEF),
                ),
                weight_norm(nn.Conv2d(1024, 1, (3, 1), padding="same")),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : tensor of shape (B, 1, T)
        """

        feature_maps = []

        B, _, T = x.shape
        rest = (self.period - (T % self.period)) % self.period

        x = torch.cat([x, torch.zeros(B, 1, rest, device=x.device)], dim=-1)

        x = x.reshape(B, 1, -1, self.period)

        for block in self.blocks:
            x = block(x)
            feature_maps.append(x)

        return x, feature_maps


class MPD(nn.Module):
    def __init__(self):
        super().__init__()
        periods = [2, 3, 5, 7, 11]

        self.sub_discriminators = nn.ModuleList([SubDiscriminator(p) for p in periods])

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

        for disc in self.sub_discriminators:
            target_output, target_fmap = disc(audio)
            pred_output, pred_fmap = disc(pred_audio)

            target_feature_maps.append(target_fmap)
            pred_feature_maps.append(pred_fmap)

            target_disc_outputs.append(target_output)
            pred_disc_outputs.append(pred_output)

        return dict(
            tpo=target_disc_outputs,
            ppo=pred_disc_outputs,
            tp_fmaps=target_feature_maps,
            pp_fmaps=pred_feature_maps,
        )
