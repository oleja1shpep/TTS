import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import Sequential
from torch.nn.utils import weight_norm

from src.transforms import MelSpectrogramConfig

LEAKY_RELU_COEF = 0.05


class ResBlock(nn.Module):
    def __init__(self, hidden, kernel_size, dilations):
        """
        hidden : int
            An integer representing channels dimension
        kernel_size : int
            Kernel size of conv
        dilations : List[List[int]]
            A list of lists of dilations
        """
        super().__init__()

        self.dilations = dilations

        self.first_convs = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv1d(
                        hidden,
                        hidden,
                        kernel_size,
                        1,
                        dilation=dilations[0][0],
                        padding="same",
                    )
                ),
                weight_norm(
                    nn.Conv1d(
                        hidden,
                        hidden,
                        kernel_size,
                        1,
                        dilation=dilations[1][0],
                        padding="same",
                    )
                ),
                weight_norm(
                    nn.Conv1d(
                        hidden,
                        hidden,
                        kernel_size,
                        1,
                        dilation=dilations[2][0],
                        padding="same",
                    )
                ),
            ]
        )

        self.second_convs = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv1d(
                        hidden,
                        hidden,
                        kernel_size,
                        1,
                        dilation=dilations[0][1],
                        padding="same",
                    )
                ),
                weight_norm(
                    nn.Conv1d(
                        hidden,
                        hidden,
                        kernel_size,
                        1,
                        dilation=dilations[1][1],
                        padding="same",
                    )
                ),
                weight_norm(
                    nn.Conv1d(
                        hidden,
                        hidden,
                        kernel_size,
                        1,
                        dilation=dilations[2][1],
                        padding="same",
                    )
                ),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : tensor of shape (B, hidden, time)
        """

        for i in range(len(self.dilations)):
            x_temp = F.leaky_relu(x, LEAKY_RELU_COEF)
            x_temp = self.first_convs[i](x_temp)
            x_temp = F.leaky_relu(x_temp, LEAKY_RELU_COEF)
            x = self.second_convs[i](x_temp) + x
        return x


class MRFBlock(nn.Module):
    """
    MRF Block
    """

    def __init__(self, hidden):
        super().__init__()
        self.kernels_r = [3, 7, 11]
        dilations = [[[1, 1], [3, 1], [5, 1]] for _ in range(len(self.kernels_r))]

        self.res_blocks = nn.ModuleList(
            [
                ResBlock(hidden=hidden, kernel_size=k, dilations=dilations[i])
                for i, k in enumerate(self.kernels_r)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : tensor of shape (B, hidden, time)
        """

        output = self.res_blocks[0](x)

        for block in self.res_blocks[1:]:
            output = output + block(x)

        return output / len(self.kernels_r)


class Generator(nn.Module):
    """
    CNN + MRF
    """

    def __init__(self, hidden=512, kernels_u=[16, 16, 4, 4]):
        """
        Args:
            n_feats (int): number of input features.
            n_tokens (int): number of tokens in the vocabulary.
            fc_hidden (int): number of hidden features.
        """
        super().__init__()

        self.init_conv = weight_norm(
            nn.Conv1d(
                in_channels=MelSpectrogramConfig.n_mels,
                out_channels=hidden,
                kernel_size=7,
                padding=3,
            )
        )

        self.blocks = Sequential(
            *[
                Sequential(
                    nn.LeakyReLU(LEAKY_RELU_COEF),
                    nn.ConvTranspose1d(
                        in_channels=hidden // (2**i),
                        out_channels=hidden // (2 ** (i + 1)),
                        kernel_size=k,
                        stride=k // 2,
                        padding=(k - (k // 2)) // 2,
                    ),
                    MRFBlock(hidden=hidden // (2 ** (i + 1))),
                )
                for i, k in enumerate(kernels_u)
            ]
        )

        self.out = Sequential(
            nn.LeakyReLU(LEAKY_RELU_COEF),
            weight_norm(
                nn.Conv1d(
                    in_channels=hidden // (2 ** len(kernels_u)),
                    out_channels=1,
                    kernel_size=7,
                    padding=3,
                )
            ),
        )

    def forward(
        self, spectrogram: torch.Tensor, audio, **batch
    ) -> dict[str, torch.Tensor]:
        """
        Model forward method.

        Args:
            spectrogram (Tensor): input spectrogram. Tensor of shape (B, mel_dim, T)
            audio (Tensor): target audui. Tensor of shape (B, 1, Time)
        Returns:
            output (dict): output dict containing pred_audio: tensor of shape (B, 1, Time)
        """

        B, _, audio_len = audio.shape

        x = self.init_conv(spectrogram)
        x = self.blocks(x)
        x = self.out(x)

        output = torch.tanh(x)

        if output.shape[-1] >= audio_len:
            output = output[:, :, :audio_len]
        else:
            rest = audio_len - output.shape[-1]
            output = torch.cat([output, torch.zeros(B, 1, rest)], dim=-1)

        return output
