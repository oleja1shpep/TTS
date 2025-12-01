import json
import os
import shutil
from pathlib import Path

import torchaudio
import wget
from tqdm import tqdm

from src.datasets.base_dataset import BaseDataset
from src.utils.io_utils import ROOT_PATH


class LJspeechDataset(BaseDataset):
    def __init__(self, part, data_dir=None, *args, **kwargs):
        if data_dir is None:
            data_dir = ROOT_PATH / "data" / "datasets" / "LJspeech"
            data_dir.mkdir(exist_ok=True, parents=True)
        self._data_dir = Path(data_dir)

        index = self._get_or_load_index(part)

        super().__init__(index, *args, **kwargs)

    def _get_or_load_index(self, part):
        index_path = self._data_dir / f"{part}_index.json"
        if index_path.exists():
            with index_path.open() as f:
                index = json.load(f)
        else:
            index = self._create_index(part)
            with index_path.open("w") as f:
                json.dump(index, f, indent=2)
        return index

    def _create_index(self, part="train"):
        if part != "train":
            raise RuntimeError("The only availible part is train")
        index = []
        split_dir = self._data_dir

        with open(split_dir / "metadata.csv", "r") as f:
            lines = f.readlines()
            for line in tqdm(lines, desc=f"Creating {part} index"):
                id, _, text = line.strip().split("|")
                audio_path = split_dir / "wavs" / f"{id}.wav"

                t_info = torchaudio.info(str(audio_path))
                length = t_info.num_frames / t_info.sample_rate

                index.append(
                    {
                        "path": str(audio_path.absolute().resolve()),
                        "text": text.lower(),
                        "audio_len": length,
                    }
                )

        return index
