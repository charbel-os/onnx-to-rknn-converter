import argparse
import os
import sys
from pathlib import Path

import numpy as np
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


def build_rknn_fp16(
    onnx_path: str,
    rknn_path: str,
    imgsz: int,
    target_platform: str = "rk3588",
) -> None:
    """Builds an FP16 RKNN model for RK3588 without INT8 calibration."""
    rknn = RKNN(verbose=True)
    try:
        print(f"--> Configuring RKNN ({target_platform}, float16, no calibration)...")
        ret = rknn.config(
            mean_values=[[0.0, 0.0, 0.0]],
            std_values=[[255.0, 255.0, 255.0]],
            target_platform=target_platform,
            float_dtype="float16",
            optimization_level=3,
            disable_rules=COMMON_DISABLE_RULES,
        )
        if ret != 0:
            print(f"Error: rknn.config() failed with code {ret}.")
            sys.exit(1)

        print(f"--> Loading ONNX model '{onnx_path}'...")
        ret = rknn.load_onnx(
            model=onnx_path,
            inputs=["images"],
            input_size_list=[[1, 3, imgsz, imgsz]],
        )
        if ret != 0:
            print(f"Error: rknn.load_onnx() failed with code {ret}.")
            sys.exit(1)

        print("--> Building FP16 RKNN model (do_quantization=False)...")
        ret = rknn.build(do_quantization=False)
        if ret != 0:
            print(f"Error: rknn.build(do_quantization=False) failed with code {ret}.")
            sys.exit(1)

        out_path = Path(rknn_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"--> Exporting FP16 RKNN model to '{out_path}'...")
        ret = rknn.export_rknn(str(out_path))
        if ret != 0:
            print(f"Error: rknn.export_rknn() failed with code {ret}.")
            sys.exit(1)

        # Optional build-time sanity check on host simulator
        ret = rknn.init_runtime(target=None)
        if ret == 0:
            dummy_nhwc = np.zeros((1, imgsz, imgsz, 3), dtype=np.uint8)
            outputs = rknn.inference(inputs=[dummy_nhwc], data_format="nhwc")
            if outputs:
                shapes = [tuple(o.shape) for o in outputs]
                print(f"--> Simulator check passed. Output tensor shapes: {shapes}")
        else:
            print(f"Warning: Simulator init returned code {ret}; skipping host test.")

        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"--> Success! Exported FP16 RKNN model '{out_path}' ({size_mb:.2f} MB).")
    finally:
        rknn.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert YOLO PT to FP16 RK3588 RKNN")
    parser.add_argument("--pt", default=os.getenv("PT_MODEL", "yolo26.pt"))
    parser.add_argument("--onnx", default=os.getenv("ONNX_MODEL", "yolo26.onnx"))
    parser.add_argument("--rknn", default=os.getenv("RKNN_MODEL", "yolo26_640_fp16_rk3588.rknn"))
    parser.add_argument("--imgsz", type=int, default=int(os.getenv("IMG_SIZE", "640")))
    parser.add_argument("--opset", type=int, default=int(os.getenv("ONNX_OPSET", "12")))
    parser.add_argument("--target", default=os.getenv("RKNN_TARGET", "rk3588"))
    args = parser.parse_args()

    onnx_path = export_to_onnx(args.pt, args.onnx, args.imgsz, args.opset)
    build_rknn_fp16(
        onnx_path=onnx_path,
        rknn_path=args.rknn,
        imgsz=args.imgsz,
        target_platform=args.target,
    )


if __name__ == "__main__":
    main()
