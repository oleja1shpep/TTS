import matplotlib.pyplot as plt
import torch
import torchaudio
from tqdm.auto import tqdm

from speechbrain.speechbrain.inference.TTS import FastSpeech2
from src.trainer.base_trainer import BaseTrainer
from src.transforms import MelSpectrogram, MelSpectrogramConfig


class Inferencer(BaseTrainer):
    """
    Inferencer (Like Trainer but for Inference) class

    The class is used to process data without
    the need of optimizers, writers, etc.
    Required to evaluate the model on the dataset, save predictions, etc.
    """

    def __init__(
        self,
        model,
        config,
        device,
        save_path,
        dataloaders=None,
        batch_transforms=None,
        skip_model_load=False,
    ):
        """
        Initialize the Inferencer.

        Args:
            model (nn.Module): PyTorch model.
            config (DictConfig): run config containing inferencer config.
            device (str): device for tensors and model.
            dataloaders (dict[DataLoader]): dataloaders for different
                sets of data.
            save_path (str): path to save model predictions and other
                information.
            metrics (dict): dict with the definition of metrics for
                inference (metrics[inference]). Each metric is an instance
                of src.metrics.BaseMetric.
            batch_transforms (dict[nn.Module] | None): transforms that
                should be applied on the whole batch. Depend on the
                tensor name.
            skip_model_load (bool): if False, require the user to set
                pre-trained checkpoint path. Set this argument to True if
                the model desirable weights are defined outside of the
                Inferencer Class.
        """
        assert (
            skip_model_load or config.inferencer.get("from_pretrained") is not None
        ), "Provide checkpoint or set skip_model_load=True"

        self.acoustic_model: FastSpeech2 = FastSpeech2.from_hparams(
            source="speechbrain/tts-fastspeech2-ljspeech",
            savedir="speechbrain/pretrained_models/tts-fastspeech2-ljspeech",
        ).to(device)
        self.acoustic_model.eval()

        self.config = config
        self.cfg_trainer = self.config.inferencer

        self.device = device

        self.model = model
        self.batch_transforms = batch_transforms

        # define dataloaders
        if dataloaders is not None:
            self.evaluation_dataloaders = {k: v for k, v in dataloaders.items()}

        # path definition

        self.save_path = save_path

        if not skip_model_load:
            # init model
            self._from_pretrained(config.inferencer.get("from_pretrained"))

        self.mel = MelSpectrogram().to(device)
        self.is_train = False

    def run_inference(self):
        """
        Run inference on each partition.

        Returns:
            part_logs (dict): part_logs[part_name] contains logs
                for the part_name partition.
        """

        for part, dataloader in self.evaluation_dataloaders.items():
            self._inference_part(part, dataloader)

    def process_batch(self, batch_idx, batch, part):
        """
        Run batch through the model, compute metrics, and
        save predictions to disk.

        Save directory is defined by save_path in the inference
        config and current partition.

        Args:
            batch_idx (int): the index of the current batch.
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (MetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type
                of the partition (train or inference).
            part (str): name of the partition. Used to define proper saving
                directory.
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform)
                and model outputs.
        """
        # BATCH SIZE = 1 important

        if ("spectrogram" not in batch) or (batch["spectrogram"] is None):
            mel_output, _, _, _ = self.acoustic_model.encode_text(batch["text"])
            batch["spectrogram"] = mel_output

        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)  # transform batch on device -- faster

        batch["pred_audio"] = self.model.generator(**batch)  # (B, 1, T)
        batch["pred_spectrogram"] = self.mel(batch["pred_audio"]).squeeze(1)

        for i in range(len(batch["id"])):
            transcription_id = batch["id"][i]
            if self.save_path is not None:
                torchaudio.save(
                    self.save_path / f"{transcription_id}.wav",
                    batch["pred_audio"][i].cpu(),
                    MelSpectrogramConfig.sr,
                )

            if self.config.inferencer.save_mel:
                self.plot_spectrogram(
                    batch["pred_spectrogram"][i].detach().cpu(),
                    batch["spectrogram"][i].detach().cpu(),
                    transcription_id,
                )

        return batch

    def plot_spectrogram(self, pred_spectrogram, spectrogram, id):
        """
        Plot spectrogram

        Args:
            spectrogram (Tensor): spectrogram tensor.
            name (None | str): optional name.
        Returns:
            image (Image): image of the spectrogram
        """
        spec_path = self.save_path / "spectrograms"
        spec_path.mkdir(exist_ok=True, parents=True)

        fig, ax = plt.subplots(2, 1, figsize=(20, 11))
        ax[0].pcolormesh(spectrogram)
        ax[0].set_title("target")

        ax[1].pcolormesh(pred_spectrogram)
        ax[1].set_title("pred")

        plt.savefig(spec_path / f"{id}.png", format="png")
        plt.close()

    def _inference_part(self, part, dataloader):
        """
        Run inference on a given partition and save predictions

        Args:
            part (str): name of the partition.
            dataloader (DataLoader): dataloader for the given partition.
        Returns:
            logs (dict): metrics, calculated on the partition.
        """

        self.is_train = False
        self.model.eval()

        # create Save dir
        if self.save_path is not None:
            (self.save_path).mkdir(exist_ok=True, parents=True)

        with torch.no_grad():
            for batch_idx, batch in tqdm(
                enumerate(dataloader),
                desc=part,
                total=len(dataloader),
            ):
                batch = self.process_batch(
                    batch_idx=batch_idx,
                    batch=batch,
                    part=part,
                )
