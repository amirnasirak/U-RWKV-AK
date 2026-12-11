#!/usr/bin/env python3
"""
U-RWKV Environment & CUDA Diagnostics Script
Tests and reports hardware, compiler, and PyTorch environment readiness
for training and evaluating U-RWKV models on Colab, Kaggle, and local systems.
"""

import sys
import os
import shutil
import platform
import subprocess
from pathlib import Path

def print_section(title):
    print("\n" + "=" * 65)
    print(f" {title}")
    print("=" * 65)

def check_environment():
    report = {}
    print_section("1. Python Environment")
    python_ver = platform.python_version()
    python_impl = platform.python_implementation()
    python_arch = platform.architecture()[0]
    print(f"Python Version:         {python_ver} ({python_impl}, {python_arch})")
    print(f"Executable:             {sys.executable}")
    print(f"Working Directory:      {os.getcwd()}")
    report['python_version'] = python_ver

    print_section("2. PyTorch & CUDA Diagnostics")
    try:
        import torch
        report['torch_installed'] = True
        report['torch_version'] = torch.__version__
        print(f"PyTorch Version:        {torch.__version__}")
        
        cuda_avail = torch.cuda.is_available()
        report['cuda_available'] = cuda_avail
        print(f"CUDA Available:         {cuda_avail}")
        
        if hasattr(torch.version, 'cuda'):
            print(f"PyTorch CUDA Build:     {torch.version.cuda}")
            report['torch_cuda_build'] = torch.version.cuda
        else:
            print("PyTorch CUDA Build:     N/A (CPU-only build)")
            report['torch_cuda_build'] = None

        if cuda_avail:
            device_count = torch.cuda.device_count()
            print(f"NVIDIA GPU Count:       {device_count}")
            report['gpu_count'] = device_count
            for i in range(device_count):
                gpu_name = torch.cuda.get_device_name(i)
                cap = torch.cuda.get_device_capability(i)
                mem_bytes = torch.cuda.get_device_properties(i).total_memory
                mem_gb = mem_bytes / (1024 ** 3)
                print(f"  [GPU {i}] Name:        {gpu_name}")
                print(f"  [GPU {i}] Compute Cap: {cap[0]}.{cap[1]}")
                print(f"  [GPU {i}] Memory:      {mem_gb:.2f} GB")
            report['primary_gpu'] = torch.cuda.get_device_name(0)
        else:
            print("NVIDIA GPU:             None detected / CUDA unavailable")
            report['primary_gpu'] = None
    except ImportError:
        report['torch_installed'] = False
        report['cuda_available'] = False
        print("PyTorch:                NOT INSTALLED")
        print("  Action required:      Install torch (e.g. pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121)")

    print_section("3. System Compilers & Toolchains")
    # Check NVCC
    nvcc_path = shutil.which("nvcc")
    if nvcc_path:
        report['nvcc_available'] = True
        report['nvcc_path'] = nvcc_path
        try:
            nvcc_ver = subprocess.check_output([nvcc_path, "--version"], universal_newlines=True)
            for line in nvcc_ver.splitlines():
                if "release" in line:
                    print(f"NVCC Path:              {nvcc_path}")
                    print(f"CUDA Compiler Version:  {line.strip()}")
                    break
        except Exception as e:
            print(f"NVCC Path:              {nvcc_path} (Failed to query version: {e})")
    else:
        report['nvcc_available'] = False
        print("NVCC (CUDA Compiler):   NOT FOUND")
        print("  Note: Required for JIT compiling the WKV custom CUDA kernel.")
        print("  Colab/Kaggle have nvcc pre-installed. For local training, install NVIDIA CUDA Toolkit.")

    # Check C++ Compiler
    cxx_compilers = ["cl", "g++", "clang++", "c++"]
    found_cxx = None
    for comp in cxx_compilers:
        p = shutil.which(comp)
        if p:
            found_cxx = (comp, p)
            break

    if found_cxx:
        report['cxx_compiler'] = found_cxx[0]
        report['cxx_path'] = found_cxx[1]
        print(f"C++ Compiler:           {found_cxx[0]} ({found_cxx[1]})")
    else:
        report['cxx_compiler'] = None
        print("C++ Compiler:           NOT FOUND")
        print("  Note: On Windows, MSVC (Visual Studio C++ build tools) is required for torch extension compilation.")
        print("  On Linux (Colab/Kaggle), g++ is standard and pre-installed.")

    print_section("4. U-RWKV CUDA Extension Path Verification")
    repo_root = Path(__file__).resolve().parent.parent
    model_file = repo_root / "models" / "v_enc_256" / "model.py"
    cuda_dir = repo_root / "models" / "components" / "transformer_learning" / "cuda"
    cpp_src = cuda_dir / "wkv_op.cpp"
    cu_src = cuda_dir / "wkv_cuda.cu"

    print(f"Repository Root:        {repo_root}")
    print(f"Canonical Model File:   {model_file.exists()} ({model_file})")
    print(f"CUDA Dir:               {cuda_dir.exists()} ({cuda_dir})")
    print(f"CUDA cpp source:        {cpp_src.exists()} ({cpp_src})")
    print(f"CUDA cu source:         {cu_src.exists()} ({cu_src})")

    all_sources_found = model_file.exists() and cpp_src.exists() and cu_src.exists()
    report['cuda_sources_verified'] = all_sources_found

    print_section("5. Overall Compatibility Assessment")
    if not report.get('torch_installed', False):
        print("STATUS: PyTorch not installed in current environment.")
        print("  Target runtime platforms: Google Colab or Kaggle (where PyTorch + CUDA are pre-installed).")
        print("  Action: For local development, install PyTorch with CUDA or CPU support.")
    elif report.get('cuda_available', False) and report.get('nvcc_available', False):
        print("STATUS: READY FOR FULL RESEARCH EXECUTION (GPU + CUDA Kernel Compilation).")
        print("  Both CUDA runtime and NVCC compiler are active.")
    elif report.get('torch_installed', False) and not report.get('cuda_available', False):
        print("STATUS: CPU-ONLY COMPATIBLE.")
        print("  Model construction and reference forward/backward pass are functional via PyTorch CPU fallback.")
        print("  For full 280-epoch training, run on Google Colab or Kaggle with GPU accelerator enabled.")
    else:
        print("STATUS: ENVIRONMENT DETECTED.")
        print(f"  PyTorch: {report.get('torch_version', 'N/A')}, CUDA Available: {report.get('cuda_available', False)}")

    print("=" * 65 + "\n")
    return report

if __name__ == "__main__":
    check_environment()
