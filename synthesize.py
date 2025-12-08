import warnings

import hydra
import torch
from hydra.utils import instantiate

from src.datasets.data_utils import get_dataloaders
from src.trainer import Inferencer
from src.utils.init_utils import set_random_seed
from src.utils.io_utils import ROOT_PATH

warnings.filterwarnings("ignore", category=UserWarning)


@hydra.main(version_base=None, config_path="src/configs", config_name="synthesize")
def main(config):
    """
    Main script for inference. Instantiates the model, and
    dataloaders. Runs Inferencer to calc and save predictions.

    Args:
        config (DictConfig): hydra experiment config.
    """
    set_random_seed(config.inferencer.seed)

    if config.inferencer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.inferencer.device

    # setup data_loader instances
    # batch_transforms should be put on device

    use_dataset = config.inferencer.input_text is None

    if use_dataset:
        dataloaders, batch_transforms = get_dataloaders(config, device)
    else:
        dataloaders = None
        batch_transforms = None

    # build model architecture, then print to console
    model = instantiate(config.model, generator_only=True).to(device)

    # save_path for model predictions
    save_path = ROOT_PATH / config.inferencer.outputs_dir
    save_path.mkdir(exist_ok=True, parents=True)

    inferencer = Inferencer(
        model=model,
        config=config,
        device=device,
        dataloaders=dataloaders,
        batch_transforms=batch_transforms,
        save_path=save_path,
        skip_model_load=False,
    )
    if use_dataset:
        inferencer.run_inference()
    else:
        batch = {
            "id": [config.inferencer.save_name],
            "text": [config.inferencer.input_text],
        }
        with torch.no_grad():
            inferencer.process_batch(0, batch, "")

    print("DONE")


if __name__ == "__main__":
    main()
