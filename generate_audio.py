import warnings
from pathlib import Path

import hydra
import torch
from hydra.utils import instantiate

from src.datasets.data_utils import get_dataloaders
from src.trainer import Inferencer
from src.utils.init_utils import set_random_seed
from src.utils.io_utils import ROOT_PATH

warnings.filterwarnings("ignore", category=UserWarning)


@hydra.main(version_base=None, config_path="src/configs", config_name="transcription")
def main(config):
    """
    Main script for inference. Instantiates the model, metrics, and
    dataloaders. Runs Inferencer to calculate metrics and (or)
    save predictions.

    Args:
        config (DictConfig): hydra experiment config.
    """
    set_random_seed(config.inferencer.seed)

    if config.inferencer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.inferencer.device

    model = instantiate(config.model, generator_only=True).to(device)

    # save_path for model predictions
    save_path: Path = ROOT_PATH / config.inferencer.outputs_dir
    save_dir = save_path.parent
    save_dir.mkdir(exist_ok=True, parents=True)

    inferencer = Inferencer(
        model=model,
        config=config,
        device=device,
        save_path=save_path,
        skip_model_load=False,
    )

    batch = {
        "id": [config.inferencer.save_name],
        "text": [config.inferencer.input_text],
    }

    with torch.no_grad():
        inferencer.process_batch(0, batch, "")
    print("DONE")


if __name__ == "__main__":
    main()
