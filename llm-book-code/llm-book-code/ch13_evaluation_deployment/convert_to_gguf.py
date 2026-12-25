"""Chapter 13.3 — Convert your merged fine-tuned model to GGUF and quantize it with llama.cpp's k-quants.

Prerequisites (one time):
  git clone --depth 1 https://github.com/ggml-org/llama.cpp
  pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
  Build llama-quantize:
    Linux/WSL:  cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON && cmake --build llama.cpp/build -j --config Release
    Windows:    download a prebuilt release zip from https://github.com/ggml-org/llama.cpp/releases
                (e.g. the "win-cuda" build) and pass --quantize_bin path\\to\\llama-quantize.exe

Run:
  python ch13_evaluation_deployment/convert_to_gguf.py --merged outputs/qwen3b/merged --types Q8_0 Q5_K_M Q4_K_M
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("--merged", required=True, help="folder produced by merge_and_export.py")
ap.add_argument("--llama_cpp", default=str(ROOT / "llama.cpp"))
ap.add_argument("--quantize_bin", help="path to llama-quantize(.exe) if not in llama.cpp/build/bin")
ap.add_argument("--types", nargs="+", default=["Q4_K_M"],
                help="Q8_0 (best quality), Q6_K, Q5_K_M, Q4_K_M (best size/quality), Q3_K_M, Q2_K")
ap.add_argument("--out_dir", default=str(ROOT / "outputs" / "gguf"))
args = ap.parse_args()

merged, lcpp, out = Path(args.merged), Path(args.llama_cpp), Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
name = merged.parent.name if merged.name == "merged" else merged.name
f16 = out / f"{name}-f16.gguf"

convert = lcpp / "convert_hf_to_gguf.py"
if not convert.exists():
    sys.exit(f"Not found: {convert}\nClone llama.cpp first (see the top of this file).")
print(f"[1/2] HF safetensors -> {f16}")
subprocess.run([sys.executable, str(convert), str(merged), "--outfile", str(f16), "--outtype", "f16"], check=True)

candidates = [args.quantize_bin] if args.quantize_bin else [
    lcpp / "build" / "bin" / "llama-quantize", lcpp / "build" / "bin" / "Release" / "llama-quantize.exe",
    shutil.which("llama-quantize")]
qbin = next((str(c) for c in candidates if c and Path(c).exists()), None)
if qbin is None:
    sys.exit("llama-quantize not found. Build llama.cpp or pass --quantize_bin (see the top of this file).")

for t in args.types:
    dst = out / f"{name}-{t}.gguf"
    print(f"[2/2] quantize {t} -> {dst}")
    subprocess.run([qbin, str(f16), str(dst), t], check=True)

print("\nSizes:")
for f in sorted(out.glob(f"{name}-*.gguf")):
    print(f"  {f.name:40s} {f.stat().st_size / 1024**3:6.2f} GB")
print(f"\nNext: edit Modelfile (FROM line) and run:\n  ollama create {name} -f ch13_evaluation_deployment/Modelfile\n  ollama run {name}")
