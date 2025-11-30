import torch
import torch.nn.functional as F
from torch import nn

from src.transforms import MelSpectrogram


class GanLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pso, ppo, **batch) -> torch.Tensor:
        loss = 0
        for po in pso:
            loss += torch.mean((po - 1) ** 2)

        for po in ppo:
            loss += torch.mean((po - 1) ** 2)

        return loss


class FMLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, ts_fmaps, ps_fmaps, tp_fmaps, pp_fmaps, **batch) -> torch.Tensor:
        loss = 0

        for disc in range(len(ts_fmaps)):
            for layer in range(len(ts_fmaps[disc])):
                t_fmap = ts_fmaps[disc][layer]
                p_fmap = ps_fmaps[disc][layer]
                loss += torch.mean((t_fmap - p_fmap).abs())

        for disc in range(len(tp_fmaps)):
            for layer in range(len(tp_fmaps[disc])):
                t_fmap = tp_fmaps[disc][layer]
                p_fmap = pp_fmaps[disc][layer]
                loss += torch.mean((t_fmap - p_fmap).abs())

        return loss * 2


class MelSpecLoss(nn.Module):
    def __init__(self):
        super().__init__()

        self.mel = MelSpectrogram()

    def forward(self, spectrogram, pred_audio, **batch) -> torch.Tensor:
        pred_spectrogram = self.mel(pred_audio)
        return F.l1_loss(pred_spectrogram, spectrogram) * 45


class GenLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mel_loss = MelSpecLoss()
        self.fm_loss = FMLoss()
        self.gan_loss = GanLoss()

    def forward(self, **batch) -> torch.Tensor:
        return self.mel_loss(**batch) + self.fm_loss(**batch) + self.gan_loss(**batch)


class DiscLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, tso, pso, tpo, ppo, **batch) -> torch.Tensor:
        loss = 0
        for to, po in zip(tso, pso):
            loss += torch.mean((to - 1) ** 2) + torch.mean(po**2)

        for to, po in zip(tpo, ppo):
            loss += torch.mean((to - 1) ** 2) + torch.mean(po**2)

        return loss


class HiFiLoss(nn.Module):
    def __init__(self):
        super().__init__()

        self.gen_loss = GenLoss()
        self.disc_loss = DiscLoss()
