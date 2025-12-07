from torch import nn

from src.model.modules import MPD, MSD, Generator

LEAKY_RELU_COEF = 0.05


class HiFiGan(nn.Module):
    """
    HiFiGan
    """

    def __init__(self, hidden=512, kernels_u=[16, 16, 4, 4], generator_only=False):
        """
        Args:
            hidden (int): number of hidden features in generator
            kernels_u list[int]: kernels for generator
            generator_only (bool): wether to create only generator
        """
        super().__init__()
        self.generator_only = generator_only
        self.generator = Generator(hidden, kernels_u)
        if not generator_only:
            self.msd = MSD()
            self.mpd = MPD()

    def __str__(self):
        """
        Model prints with the number of parameters.
        """
        all_parameters = sum([p.numel() for p in self.parameters()])

        if not self.generator_only:
            gen_parameters = sum([p.numel() for p in self.generator.parameters()])
            msd_parameters = sum([p.numel() for p in self.msd.parameters()])
            mpd_parameters = sum([p.numel() for p in self.mpd.parameters()])

        trainable_parameters = sum(
            [p.numel() for p in self.parameters() if p.requires_grad]
        )

        result_info = super().__str__()
        result_info = result_info + f"\nAll parameters: {all_parameters}"
        if not self.generator_only:
            result_info = result_info + f"\nGenerator parameters: {gen_parameters}"
            result_info = result_info + f"\nMSD parameters: {msd_parameters}"
            result_info = result_info + f"\nMPD parameters: {mpd_parameters}"
        result_info = result_info + f"\nTrainable parameters: {trainable_parameters}"

        return result_info
