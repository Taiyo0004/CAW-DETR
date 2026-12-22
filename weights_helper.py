from pathlib import Path

import requests
from tqdm import tqdm

GDRIVE_FILE_ID = "1px0LI4gLBW6ferrTtJaV0Ir9phfGpWDT"
DEFAULT_WEIGHTS_PATH = Path("weights/caw_detr_medium_9cls.pth")
DOWNLOAD_URL = (
    f"https://drive.usercontent.google.com/download"
    f"?id={GDRIVE_FILE_ID}&export=download&confirm=t"
)


def ensure_default_weights():
    if DEFAULT_WEIGHTS_PATH.exists() and DEFAULT_WEIGHTS_PATH.stat().st_size > 100_000_000:
        return str(DEFAULT_WEIGHTS_PATH)

    DEFAULT_WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = DEFAULT_WEIGHTS_PATH.with_suffix(".pth.part")

    print("Downloading pretrained CAW-DETR weights (~128 MB) from Google Drive...")
    response = requests.get(DOWNLOAD_URL, stream=True, timeout=60)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))
    with open(tmp_path, "wb") as f:
        with tqdm(total=total_size, unit="B", unit_scale=True, desc="caw_detr_medium_9cls.pth") as bar:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))

    if tmp_path.stat().st_size < 100_000_000:
        tmp_path.unlink()
        raise RuntimeError(
            "Download failed or Google Drive returned a web page instead of the .pth file. "
            f"Download manually from: https://drive.google.com/file/d/{GDRIVE_FILE_ID}/view"
        )

    tmp_path.replace(DEFAULT_WEIGHTS_PATH)
    print("Saved weights to:", DEFAULT_WEIGHTS_PATH)
    return str(DEFAULT_WEIGHTS_PATH)
