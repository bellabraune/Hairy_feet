import kagglehub
from pathlib import Path

def get_data(data_ref, dest_dir):
    dest_dir.mkdir(parents=True, exist_ok=True)

    # if the train & test data folders already exist, skips the download
    if (dest_dir / "Training").is_dir() and (dest_dir / "Testing").is_dir():
        print("Dataset already exists in folder", dest_dir)
        return

    kagglehub.dataset_download(data_ref, output_dir=dest_dir)


if __name__ == "__main__":
    data = "masoudnickparvar/brain-tumor-mri-dataset"
    data_dir = Path(__file__).resolve().parents[1] / "data"
    get_data(data, data_dir)
