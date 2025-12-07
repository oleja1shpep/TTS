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
    batch = dict()

    if "spectrogram" in dataset_items[0]:
        batch["spectrogram"] = torch.nn.utils.rnn.pad_sequence(
            [item["spectrogram"].squeeze(0).transpose(0, 1) for item in dataset_items],
            batch_first=True,
            padding_value=MelSpectrogramConfig.pad_value,
        ).transpose(1, 2)
    else:
        batch["spectrogram"] = None

    if "audio" in dataset_items[0]:
        batch["audio"] = torch.nn.utils.rnn.pad_sequence(
            [item["audio"].squeeze(0) for item in dataset_items],
            batch_first=True,
        ).unsqueeze(1)
    else:
        batch["audio"] = None

    batch["id"] = [item["id"] for item in dataset_items]  # always in dataset

    batch["text"] = (
        [item["text"] for item in dataset_items] if "text" in dataset_items[0] else None
    )

    batch["audio_len"] = (
        [item["audio_len"] for item in dataset_items]
        if "audio_len" in dataset_items[0]
        else None
    )

    return batch
