# Download the RadImageNet InceptionV3 weights from Hugging Face. 
# weights retrieved from Hugging Face: 
# https://huggingface.co/molinamarc/syntheva/blob/main/RadImageNet_models/RadImageNet-InceptionV3_notop.h5

from pathlib import Path

from huggingface_hub import hf_hub_download

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def get_radimagenet_weights():
    """
    Returns the path to the InceptionV3 weights, downloading them once and 
    storing them in the folder models created above.
    """
    path = hf_hub_download(
        repo_id="molinamarc/syntheva",
        filename="RadImageNet_models/RadImageNet-InceptionV3_notop.h5",
        local_dir=MODELS_DIR,
    )
    print("RadImageNet weights:", path)
    return path 