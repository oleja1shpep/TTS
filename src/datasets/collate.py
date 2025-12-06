import torch

from src.transforms import MelSpectrogramConfig


def collate_fn(dataset_items: list[dict]):
    """
    Collate and pad fields in the dataset items.
    Converts individual items into a batch.

    Args:
        dataset_items (list[dict]): list of objects from
            dataset.__getitem__.
    Returns:
        result_batch (dict[Tensor]): dict, containing batch-version
            of the tensors.
    """
    spectrogram = torch.nn.utils.rnn.pad_sequence(
        [item["spectrogram"].squeeze(0).transpose(0, 1) for item in dataset_items],
        batch_first=True,
        padding_value=MelSpectrogramConfig.pad_value,
    ).transpose(1, 2)

    audio = torch.nn.utils.rnn.pad_sequence(
        [item["audio"].squeeze(0) for item in dataset_items],
        batch_first=True,
    ).unsqueeze(1)

    return dict(
        text=[item["text"] for item in dataset_items],
        audio_len=[item["audio_len"] for item in dataset_items],
        spectrogram=spectrogram,
        audio=audio,
    )
