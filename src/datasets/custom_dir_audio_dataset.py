from pathlib import Path

import torchaudio

from src.datasets.base_dataset import BaseDataset


class CustomDirAudioDataset(BaseDataset):
    def __init__(self, data_dir, use_audio, *args, **kwargs):
        index = []
        for path in Path(data_dir).iterdir():
            entry = {}
            if use_audio:  # if using dataset with audios
                if path.suffix in [".mp3", ".wav", ".flac", ".m4a"]:
                    entry["id"] = path.stem
                    entry["audio_path"] = str(path.absolute().resolve())
                    t_info = torchaudio.info(str(path))
                    length = t_info.num_frames / t_info.sample_rate
                    entry["audio_len"] = length

                if len(entry) > 0:
                    index.append(entry)
            else:
                # if using dataset with text transcriptions
                if path.suffix in [".txt"]:
                    entry["id"] = path.stem
                    with path.open() as f:
                        entry["text"] = f.read().strip()
                if len(entry) > 0:
                    index.append(entry)
        super().__init__(index, *args, **kwargs)
