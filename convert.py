import argparse
import os
import re
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import List

from rknn.api import RKNN
from ultralytics import YOLO

DEFAULT_CALIB_ZIP_URL = (
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
)
COMMON_DISABLE_RULES = ["fuse_exmatmul_add_mul_exsoftmax13_exmatmul_to_sdpa"]


def parse_bool_env(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def collect_images(root_dir: Path, max_images: int) -> List[str]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted(
        str(p.resolve())
        for p in root_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in exts
    )[:max_images]


def download_calibration_dataset(
    zip_url: str,
    download_dir: Path,
    dataset_txt: str,
    max_images: int,
) -> str:
    """Downloads a calibration archive directly and writes dataset.txt."""
    print(f"--> Downloading calibration dataset from: {zip_url}")
    if download_dir.exists():
        shutil.rmtree(download_dir)
    download_dir.mkdir(parents=True, exist_ok=True)

    zip_path = download_dir / "calib_dataset.zip"
    extract_dir = download_dir / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)

    try:
        urllib.request.urlretrieve(zip_url, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    except Exception as exc:
        print(f"Error: Failed to download/extract calibration archive: {exc}")
        sys.exit(1)

    images = collect_images(extract_dir, max_images=max_images)
    if not images:
        print(f"Error: No image files found inside '{zip_url}'.")
        sys.exit(1)

    with open(dataset_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(images) + "\n")

    print(f"--> Prepared {len(images)} downloaded calibration images -> {dataset_txt}")
    return dataset_txt


def export_to_onnx(pt_model: str, onnx_model: str, imgsz: int, opset: int = 12) -> str:
    """Exports yolo26.pt to a static ONNX graph compatible with RKNN-Toolkit2."""
    pt_path = Path(pt_model)
    if not pt_path.is_file():
        print(f"Error: PyTorch checkpoint '{pt_model}' not found.")
        sys.exit(1)

    print(f"--> Exporting '{pt_model}' to ONNX (imgsz={imgsz}, opset={opset}, static)...")
    model = YOLO(str(pt_path))
    exported = model.export(
        format="onnx",
        imgsz=imgsz,
        simplify=True,
        dynamic=False,
        opset=opset,
    )

    candidate = Path(exported) if exported else Path(onnx_model)
    if not candidate.is_file() and Path(onnx_model).is_file():
        candidate = Path(onnx_model)

    if not candidate.is_file():
        print("Error: ONNX export did not create a valid output file.")
        sys.exit(1)

    if str(candidate.resolve()) != str(Path(onnx_model).resolve()):
        Path(onnx_model).write_bytes(candidate.read_bytes())

    size_mb = Path(onnx_model).stat().st_size / (1024 * 1024)
    print(f"--> Exported ONNX '{onnx_model}' ({size_mb:.2f} MB)")
    return onnx_model


def apply_fp16_head_to_cfg(cfg_path: Path, patterns: List[str]) -> int:
    """
    Updates matching head/output layer entries in RKNN's .quantization.cfg
    from int8 to float16 while avoiding numeric calibration fields.
    """
    if not cfg_path.is_file():
        print(f"Warning: '{cfg_path}' not found; skipping FP16 head layer edits.")
        return 0

    lines = cfg_path.read_text(encoding="utf-8").splitlines()
    regexes = [re.compile(p, re.IGNORECASE) for p in patterns]

    active_match = False
    updated_lines: List[str] = []
    fp16_count = 0

    for line in lines:
        stripped = line.strip()
        indent_len = len(line) - len(line.lstrip(" "))

        if stripped and not stripped.startswith("#"):
            if indent_len <= 2:
                active_match = any(r.search(stripped) for r in regexes)
            elif any(r.search(stripped) for r in regexes):
                active_match = True

            if active_match or any(r.search(stripped) for r in regexes):
                is_stat_field = re.search(
                    r"\b(min|max|scale|zero_point|ori_min|ori_max)\b",
                    stripped,
                    flags=re.IGNORECASE,
                )
                if not is_stat_field and re.search(r"\bint8\b", stripped, flags=re.IGNORECASE):
                    new_line = re.sub(r"\bint8\b", "float16", line, flags=re.IGNORECASE)
                    if new_line != line:
                        line = new_line
                        fp16_count += 1

        updated_lines.append(line)

    cfg_path.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")
    print(f"--> Set {fp16_count} head/output entries to float16 in '{cfg_path}'.")
    if fp16_count == 0:
        tail = [
            ln.strip()
            for ln in lines
            if ln.strip() and not ln.strip().startswith("#")
        ][-20:]
        print("--> Sample tail lines in .quantization.cfg:")
        for item in tail:
            print(f"    {item}")
    return fp16_count


def build_rknn(
    onnx_path: str,
    rknn_path: str,
    dataset_txt: str,
    quant_algorithm: str,
    fp16_head: bool,
    head_patterns: List[str],
) -> None:
    """Builds INT8 or Hybrid (INT8 + FP16 head) RKNN model for RK3588."""
    if fp16_head:
        base = str(Path(onnx_path).with_suffix(""))
        cfg_file = Path(f"{base}.quantization.cfg")
        model_file = f"{base}.model"
        data_file = f"{base}.data"

        # Step 1: Configure, load ONNX, and run hybrid_quantization_step1
        rknn1 = RKNN(verbose=True)
        try:
            print(
                f"--> [Step 1] Configuring RKNN (rk3588, w8a8, algorithm={quant_algorithm})..."
            )
            ret = rknn1.config(
                mean_values=[[0.0, 0.0, 0.0]],
                std_values=[[255.0, 255.0, 255.0]],
                target_platform="rk3588",
                quantized_algorithm=quant_algorithm,
                quantized_dtype="w8a8",
                optimization_level=3,
                disable_rules=COMMON_DISABLE_RULES,
            )
            if ret != 0:
                print("Error: rknn1.config() failed.")
                sys.exit(1)

            ret = rknn1.load_onnx(model=onnx_path)
            if ret != 0:
                print("Error: rknn1.load_onnx() failed.")
                sys.exit(1)

            print("--> [Step 1] Running hybrid_quantization_step1...")
            ret = rknn1.hybrid_quantization_step1(dataset=dataset_txt)
            if ret != 0:
                print("Error: rknn1.hybrid_quantization_step1() failed.")
                sys.exit(1)
        finally:
            rknn1.release()

        apply_fp16_head_to_cfg(cfg_file, head_patterns)

        # Step 2: Fresh RKNN instance — do NOT call load_onnx() or rknn2.config()
        rknn2 = RKNN(verbose=True)
        try:
            print("--> [Step 2] Running hybrid_quantization_step2...")
            ret = rknn2.hybrid_quantization_step2(
                model_input=model_file,
                data_input=data_file,
                model_quantization_cfg=str(cfg_file),
            )
            if ret != 0:
                print("Error: rknn2.hybrid_quantization_step2() failed.")
                sys.exit(1)

            print(f"--> [Step 2] Exporting RKNN model to '{rknn_path}'...")
            ret = rknn2.export_rknn(rknn_path)
            if ret != 0:
                print("Error: rknn2.export_rknn() failed.")
                sys.exit(1)

            print(f"--> Success! Exported hybrid RKNN model '{rknn_path}'.")
        finally:
            rknn2.release()
    else:
        rknn = RKNN(verbose=True)
        try:
            print(
                f"--> Configuring RKNN (rk3588, w8a8, algorithm={quant_algorithm})..."
            )
            ret = rknn.config(
                mean_values=[[0.0, 0.0, 0.0]],
                std_values=[[255.0, 255.0, 255.0]],
                target_platform="rk3588",
                quantized_algorithm=quant_algorithm,
                quantized_dtype="w8a8",
                optimization_level=3,
                disable_rules=COMMON_DISABLE_RULES,
            )
            if ret != 0:
                print("Error: rknn.config() failed.")
                sys.exit(1)

            ret = rknn.load_onnx(model=onnx_path)
            if ret != 0:
                print("Error: rknn.load_onnx() failed.")
                sys.exit(1)

            ret = rknn.build(do_quantization=True, dataset=dataset_txt)
            if ret != 0:
                print("Error: rknn.build() failed.")
                sys.exit(1)

            print(f"--> Exporting RKNN model to '{rknn_path}'...")
            ret = rknn.export_rknn(rknn_path)
            if ret != 0:
                print("Error: rknn.export_rknn() failed.")
                sys.exit(1)

            print(f"--> Success! Exported INT8 RKNN model '{rknn_path}'.")
        finally:
            rknn.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert YOLO26 PT to RK3588 RKNN")
    parser.add_argument("--pt", default=os.getenv("PT_MODEL", "yolo26.pt"))
    parser.add_argument("--onnx", default=os.getenv("ONNX_MODEL", "yolo26.onnx"))
    parser.add_argument("--rknn", default=os.getenv("RKNN_MODEL", "yolo26_640_rk3588.rknn"))
    parser.add_argument("--imgsz", type=int, default=int(os.getenv("IMG_SIZE", "640")))
    parser.add_argument("--opset", type=int, default=int(os.getenv("ONNX_OPSET", "12")))
    parser.add_argument("--dataset-txt", default=os.getenv("DATASET_TXT", "dataset.txt"))
    parser.add_argument(
        "--max-calib", type=int, default=int(os.getenv("MAX_CALIB_IMAGES", "200"))
    )
    parser.add_argument(
        "--calib-zip-url",
        default=os.getenv("CALIB_ZIP_URL", DEFAULT_CALIB_ZIP_URL),
    )
    parser.add_argument(
        "--quant-algorithm",
        choices=["normal", "kl_divergence"],
        default=os.getenv("QUANT_ALGORITHM", "normal").strip().lower(),
    )
    parser.add_argument(
        "--fp16-head",
        action="store_true",
        default=parse_bool_env("FP16_HEAD", default=True),
    )
    parser.add_argument(
        "--no-fp16-head",
        action="store_false",
        dest="fp16_head",
    )
    parser.add_argument(
        "--head-pattern",
        action="append",
        dest="head_patterns",
        default=None,
    )
    args = parser.parse_args()

    head_patterns = args.head_patterns or [
        r"/model\.21/",
        r"cv2\.|cv3\.|dfl",
        r"output0",
    ]

    onnx_path = export_to_onnx(args.pt, args.onnx, args.imgsz, args.opset)
    dataset_txt = download_calibration_dataset(
        zip_url=args.calib_zip_url,
        download_dir=Path(os.getenv("CALIB_DOWNLOAD_DIR", "_downloaded_calib")),
        dataset_txt=args.dataset_txt,
        max_images=args.max_calib,
    )
    build_rknn(
        onnx_path=onnx_path,
        rknn_path=args.rknn,
        dataset_txt=dataset_txt,
        quant_algorithm=args.quant_algorithm,
        fp16_head=args.fp16_head,
        head_patterns=head_patterns,
    )


if __name__ == "__main__":
    main()
