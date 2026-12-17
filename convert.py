import argparse
import os
import sys
from pathlib import Path

from rknn.api import RKNN
from ultralytics import YOLO

COMMON_DISABLE_RULES = ["fuse_exmatmul_add_mul_exsoftmax13_exmatmul_to_sdpa"]


def export_to_onnx(pt_model: str, onnx_model: str, imgsz: int, opset: int = 12) -> str:
    """Exports YOLO PT weights to a static ONNX graph compatible with RKNN-Toolkit2."""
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


def build_rknn_fp16(onnx_path: str, rknn_path: str) -> None:
    """Builds an FP16 RKNN model for RK3588 without INT8 calibration."""
    rknn = RKNN(verbose=True)
    try:
        print("--> Configuring RKNN (rk3588, float16, no calibration)...")
        ret = rknn.config(
            mean_values=[[0.0, 0.0, 0.0]],
            std_values=[[255.0, 255.0, 255.0]],
            target_platform="rk3588",
            float_dtype="float16",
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

        print("--> Building FP16 RKNN model (do_quantization=False)...")
        ret = rknn.build(do_quantization=False)
        if ret != 0:
            print("Error: rknn.build(do_quantization=False) failed.")
            sys.exit(1)

        print(f"--> Exporting FP16 RKNN model to '{rknn_path}'...")
        ret = rknn.export_rknn(rknn_path)
        if ret != 0:
            print("Error: rknn.export_rknn() failed.")
            sys.exit(1)

        print(f"--> Success! Exported FP16 RKNN model '{rknn_path}'.")
    finally:
        rknn.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert YOLO26 PT to FP16 RK3588 RKNN")
    parser.add_argument("--pt", default=os.getenv("PT_MODEL", "yolo26.pt"))
    parser.add_argument("--onnx", default=os.getenv("ONNX_MODEL", "yolo26.onnx"))
    parser.add_argument("--rknn", default=os.getenv("RKNN_MODEL", "yolo26_640_fp16_rk3588.rknn"))
    parser.add_argument("--imgsz", type=int, default=int(os.getenv("IMG_SIZE", "640")))
    parser.add_argument("--opset", type=int, default=int(os.getenv("ONNX_OPSET", "12")))
    args = parser.parse_args()

    onnx_path = export_to_onnx(args.pt, args.onnx, args.imgsz, args.opset)
    build_rknn_fp16(onnx_path=onnx_path, rknn_path=args.rknn)


if __name__ == "__main__":
    main()import argparse
import os
import sys
from pathlib import Path

from rknn.api import RKNN
from ultralytics import YOLO

COMMON_DISABLE_RULES = ["fuse_exmatmul_add_mul_exsoftmax13_exmatmul_to_sdpa"]


def export_to_onnx(pt_model: str, onnx_model: str, imgsz: int, opset: int = 12) -> str:
    """Exports YOLO PT weights to a static ONNX graph compatible with RKNN-Toolkit2."""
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


def build_rknn_fp16(onnx_path: str, rknn_path: str) -> None:
    """Builds an FP16 RKNN model for RK3588 without INT8 calibration."""
    rknn = RKNN(verbose=True)
    try:
        print("--> Configuring RKNN (rk3588, float16, no calibration)...")
        ret = rknn.config(
            mean_values=[[0.0, 0.0, 0.0]],
            std_values=[[255.0, 255.0, 255.0]],
            target_platform="rk3588",
            float_dtype="float16",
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

        print("--> Building FP16 RKNN model (do_quantization=False)...")
        ret = rknn.build(do_quantization=False)
        if ret != 0:
            print("Error: rknn.build(do_quantization=False) failed.")
            sys.exit(1)

        print(f"--> Exporting FP16 RKNN model to '{rknn_path}'...")
        ret = rknn.export_rknn(rknn_path)
        if ret != 0:
            print("Error: rknn.export_rknn() failed.")
            sys.exit(1)

        print(f"--> Success! Exported FP16 RKNN model '{rknn_path}'.")
    finally:
        rknn.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert YOLO26 PT to FP16 RK3588 RKNN")
    parser.add_argument("--pt", default=os.getenv("PT_MODEL", "yolo26.pt"))
    parser.add_argument("--onnx", default=os.getenv("ONNX_MODEL", "yolo26.onnx"))
    parser.add_argument("--rknn", default=os.getenv("RKNN_MODEL", "yolo26_640_fp16_rk3588.rknn"))
    parser.add_argument("--imgsz", type=int, default=int(os.getenv("IMG_SIZE", "640")))
    parser.add_argument("--opset", type=int, default=int(os.getenv("ONNX_OPSET", "12")))
    args = parser.parse_args()

    onnx_path = export_to_onnx(args.pt, args.onnx, args.imgsz, args.opset)
    build_rknn_fp16(onnx_path=onnx_path, rknn_path=args.rknn)


if __name__ == "__main__":
    main()
