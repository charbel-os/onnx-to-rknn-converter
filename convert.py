import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path
from ultralytics import YOLO
from rknn.api import RKNN

PT_MODEL = os.getenv("PT_MODEL", "yolo26.pt")
ONNX_MODEL = os.getenv("ONNX_MODEL", "yolo26.onnx")
RKNN_MODEL = os.getenv("RKNN_MODEL", "yolo26_640_int8.rknn")
DATASET_TXT = os.getenv("DATASET_TXT", "dataset.txt")
IMG_SIZE = int(os.getenv("IMG_SIZE", "640"))
MAX_CALIB_IMAGES = int(os.getenv("MAX_CALIB_IMAGES", "200"))

CALIB_ZIP_URL = os.getenv(
    "CALIB_ZIP_URL",
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip",
)
CALIB_DOWNLOAD_DIR = Path(os.getenv("CALIB_DOWNLOAD_DIR", "_downloaded_calib"))


def download_and_prepare_dataset() -> str:
    """Downloads calibration archive directly and writes dataset.txt without local search."""
    print(f"--> Downloading calibration dataset from: {CALIB_ZIP_URL}")
    if CALIB_DOWNLOAD_DIR.exists():
        shutil.rmtree(CALIB_DOWNLOAD_DIR)
    CALIB_DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

    zip_path = CALIB_DOWNLOAD_DIR / "calib_dataset.zip"
    extract_dir = CALIB_DOWNLOAD_DIR / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)

    try:
        urllib.request.urlretrieve(CALIB_ZIP_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    except Exception as exc:
        print(f"Error: Failed to download or extract calibration dataset: {exc}")
        sys.exit(1)

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = sorted(
        str(p.resolve())
        for p in extract_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in exts
    )[:MAX_CALIB_IMAGES]

    if not images:
        print(f"Error: No image files found inside downloaded archive '{CALIB_ZIP_URL}'.")
        sys.exit(1)

    with open(DATASET_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(images) + "\n")

    print(f"--> Prepared {len(images)} downloaded calibration images -> {DATASET_TXT}")
    return DATASET_TXT


def export_to_onnx() -> str:
    """Exports yolo26.pt to a static ONNX graph compatible with RKNN-Toolkit2."""
    if not Path(PT_MODEL).is_file():
        print(f"Error: PyTorch checkpoint '{PT_MODEL}' not found.")
        sys.exit(1)

    print(f"--> Exporting '{PT_MODEL}' to ONNX (imgsz={IMG_SIZE}, opset=12, static)...")
    model = YOLO(PT_MODEL)

    exported_path = model.export(
        format="onnx",
        imgsz=IMG_SIZE,
        simplify=True,
        dynamic=False,
        opset=12,
    )

    onnx_path = Path(exported_path) if exported_path else Path(ONNX_MODEL)
    if not onnx_path.is_file() and Path(ONNX_MODEL).is_file():
        onnx_path = Path(ONNX_MODEL)

    if not onnx_path.is_file():
        print("Error: ONNX export did not produce a valid model file.")
        sys.exit(1)

    if str(onnx_path) != ONNX_MODEL:
        Path(ONNX_MODEL).write_bytes(onnx_path.read_bytes())

    print(f"--> ONNX ready at '{ONNX_MODEL}' ({Path(ONNX_MODEL).stat().st_size / (1024 * 1024):.2f} MB)")
    return ONNX_MODEL


def build_rknn(onnx_path: str, dataset_txt: str) -> None:
    """Builds and exports an INT8 RKNN model for Rockchip RK3588."""
    rknn = RKNN(verbose=True)

    try:
        print("--> Configuring RKNN target for RK3588 (INT8 w8a8)...")
        ret = rknn.config(
            mean_values=[[0.0, 0.0, 0.0]],
            std_values=[[255.0, 255.0, 255.0]],
            target_platform="rk3588",
            quantized_algorithm="kl_divergence",
            quantized_dtype="w8a8",
            optimization_level=3,
            disable_rules=["fuse_exmatmul_add_mul_exsoftmax13_exmatmul_to_sdpa"],
        )
        if ret != 0:
            print("Error: rknn.config() failed.")
            sys.exit(1)

        print(f"--> Loading ONNX model '{onnx_path}'...")
        ret = rknn.load_onnx(model=onnx_path)
        if ret != 0:
            print("Error: rknn.load_onnx() failed.")
            sys.exit(1)

        print("--> Building INT8 RKNN model with calibration dataset...")
        ret = rknn.build(do_quantization=True, dataset=dataset_txt)
        if ret != 0:
            print("Error: rknn.build() failed.")
            sys.exit(1)

        print(f"--> Exporting RKNN model to '{RKNN_MODEL}'...")
        ret = rknn.export_rknn(RKNN_MODEL)
        if ret != 0:
            print("Error: rknn.export_rknn() failed.")
            sys.exit(1)

        print(f"--> Success! Generated '{RKNN_MODEL}' for RK3588.")
    finally:
        rknn.release()


def main() -> None:
    onnx_path = export_to_onnx()
    dataset_txt = download_and_prepare_dataset()
    build_rknn(onnx_path, dataset_txt)


if __name__ == "__main__":
    main()
