from pathlib import Path

import pandas as pd
import torch

from src.logger.utils import plot_spectrogram
from src.metrics.tracker import MetricTracker
from src.metrics.utils import calc_cer, calc_wer
from src.trainer.base_trainer import BaseTrainer
from src.transforms import MelSpectrogramConfig


class Trainer(BaseTrainer):
    """
    Trainer class. Defines the logic of batch logging and processing.
    """

    def process_batch(self, batch_idx, batch, metrics: MetricTracker):
        """
        Run batch through the model, compute metrics, compute loss,
        and do training step (during training stage).

        The function expects that criterion aggregates all losses
        (if there are many) into a single one defined in the 'loss' key.

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (MetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type of
                the partition (train or inference).
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform),
                model outputs, and losses.
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)  # transform batch on device -- faster

        metric_funcs = self.metrics["inference"]
        if self.is_train:
            metric_funcs = self.metrics["train"]
            self.d_optimizer.zero_grad()

        with torch.autocast(device_type="cuda"):
            pred_audio: torch.Tensor = self.model.generator(**batch)

            if self.is_train:
                s_outputs = self.model.msd(**batch, pred_audio=pred_audio.detach())
                p_outputs = self.model.mpd(**batch, pred_audio=pred_audio.detach())

                batch["disc_loss"] = self.criterion.disc_loss(**(s_outputs | p_outputs))

        if self.is_train:
            self.d_scaler.scale(
                batch["disc_loss"]
            ).backward()  # sum of all losses is always called loss
            self.d_scaler.unscale_(self.d_optimizer)
            self._clip_grad_norm(generator=False)  # clip gradients
            self.d_scaler.step(self.d_optimizer)
            self.d_scaler.update()
            if self.d_lr_scheduler is not None:
                self.d_lr_scheduler.step()
        if self.is_train:
            self.train_metrics.update(
                "grad_norm (discriminator)", self._get_grad_norm(generator=False)
            )

        if self.is_train:
            self.g_optimizer.zero_grad()

        pred_spectrogram = self.mel(pred_audio).squeeze(1)
        batch["pred_audio"] = pred_audio
        batch["pred_spectrogram"] = pred_spectrogram

        with torch.autocast(device_type="cuda"):
            if self.is_train:
                s_outputs = self.model.msd(**batch)
                p_outputs = self.model.mpd(**batch)

                tmp_batch = s_outputs | p_outputs | batch
                batch["adv_loss"] = self.criterion.adv_loss(**tmp_batch)
                batch["mel_loss"] = self.criterion.mel_loss(**tmp_batch)
                batch["fm_loss"] = self.criterion.fm_loss(**tmp_batch)
                batch["gen_loss"] = (
                    batch["adv_loss"]
                    + batch["mel_loss"] * self.criterion.mel_coef
                    + batch["fm_loss"] * self.criterion.fm_coef
                )

        if self.is_train:
            self.g_scaler.scale(
                batch["gen_loss"]
            ).backward()  # sum of all losses is always called loss
            self.g_scaler.unscale_(self.g_optimizer)
            self._clip_grad_norm(generator=True)  # clip gradients
            self.g_scaler.step(self.g_optimizer)
            self.g_scaler.update()

            if self.g_lr_scheduler is not None:
                self.g_lr_scheduler.step()

        if self.is_train:
            self.train_metrics.update(
                "grad_norm (generator)", self._get_grad_norm(generator=True)
            )

            # update metrics for each loss (in case of multiple losses)
            for loss_name in self.config.writer.loss_names:
                metrics.update(loss_name, batch[loss_name].item())

        for met in metric_funcs:
            metrics.update(met.name, met(**batch))
        return batch

    def _log_batch(self, batch_idx, batch, mode="train"):
        """
        Log data from batch. Calls self.writer.add_* to log data
        to the experiment tracker.

        Args:
            batch_idx (int): index of the current batch.
            batch (dict): dict-based batch after going through
                the 'process_batch' function.
            mode (str): train or inference. Defines which logging
                rules to apply.
        """
        # method to log data from you batch
        # such as audio, text or images, for example

        # logging scheme might be different for different partitions
        if mode == "train":  # the method is called only every self.log_step steps
            self.log_spectrogram(**batch)
            self.log_audio(**batch)
        else:
            # Log Stuff
            self.log_spectrogram(**batch)
            self.log_audio(**batch)

    def log_spectrogram(self, spectrogram, pred_spectrogram, **batch):
        spectrogram_for_plot = spectrogram[0].detach().cpu()
        image = plot_spectrogram(spectrogram_for_plot)
        self.writer.add_image("spectrogram", image)

        pred_spectrogram_for_plot = pred_spectrogram[0].detach().cpu()
        pred_image = plot_spectrogram(pred_spectrogram_for_plot)
        self.writer.add_image("pred_spectrogram", pred_image)

    def log_audio(self, audio, pred_audio, audio_len, **batch):
        if self.is_train:
            self.writer.add_audio("target_audio", audio[0], MelSpectrogramConfig.sr)
            self.writer.add_audio("pred_audio", pred_audio[0], MelSpectrogramConfig.sr)
        else:
            self.writer.add_audio(
                "target_audio",
                audio[0, :, : int(audio_len[0] * MelSpectrogramConfig.sr)],
                MelSpectrogramConfig.sr,
            )
            self.writer.add_audio(
                "pred_audio",
                pred_audio[0, :, : int(audio_len[0] * MelSpectrogramConfig.sr)],
                MelSpectrogramConfig.sr,
            )

    def log_predictions(
        self, text, log_probs, log_probs_length, audio_path, examples_to_log=10, **batch
    ):
        argmax_inds = log_probs.cpu().argmax(-1).numpy()
        argmax_inds = [
            inds[: int(ind_len)]
            for inds, ind_len in zip(argmax_inds, log_probs_length.numpy())
        ]
        argmax_texts_raw = [self.text_encoder.decode(inds) for inds in argmax_inds]
        argmax_texts = [self.text_encoder.ctc_decode(inds) for inds in argmax_inds]
        tuples = list(zip(argmax_texts, text, argmax_texts_raw, audio_path))

        rows = {}
        for pred, target, raw_pred, audio_path in tuples[:examples_to_log]:
            target = self.text_encoder.normalize_text(target)
            wer = calc_wer(target, pred) * 100
            cer = calc_cer(target, pred) * 100

            rows[Path(audio_path).name] = {
                "target": target,
                "raw prediction": raw_pred,
                "predictions": pred,
                "wer": wer,
                "cer": cer,
            }
        self.writer.add_table(
            "predictions", pd.DataFrame.from_dict(rows, orient="index")
        )
