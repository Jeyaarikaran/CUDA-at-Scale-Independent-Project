# CUDA at Scale - Independent Project

## GPU-Accelerated High-Performance Batch Image Processing

![CUDA](https://img.shields.io/badge/NVIDIA-CUDA-76B900)
![C++](https://img.shields.io/badge/C++-17-blue)
![Python](https://img.shields.io/badge/Python-3-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-Image_Processing-red)
![License](https://img.shields.io/badge/License-MIT-green)

## Author

Jeyaarikaran P

## Project Overview

This project implements a GPU-accelerated batch image processing
application using NVIDIA CUDA C++, OpenCV and Python.

The application is designed to process 1,000 handwritten digit
images in a single execution using four custom CUDA kernels.

A sequential CPU reference implementation measures comparative
performance and verifies computational correctness. Independent
NumPy validation verifies the saved GPU-generated PNG images.

## Aim

To develop a scalable parallel image processing system using CUDA
and evaluate its performance and correctness against a CPU reference.

## Objectives

- Implement custom CUDA image processing kernels.
- Process hundreds of images in a single execution.
- Demonstrate GPU thread and block organization.
- Use CUDA constant memory for convolution weights.
- Apply automatic GPU memory management.
- Compare CPU and GPU computation times.
- Validate output pixels independently.
- Evaluate scalability across different workload sizes.
- Generate reproducible execution evidence.

## Technologies

- NVIDIA CUDA C++17
- CUDA Runtime API
- OpenCV
- Python
- NumPy
- Pandas
- Matplotlib
- Pillow
- Scikit-learn
- Google Colab and Jupyter Notebook

## Dataset

The Scikit-learn Handwritten Digits dataset contains 1,797 images
of handwritten numerical characters.

| Property | Value |
|---|---|
| Selected images | 1000 |
| Original resolution | 8 x 8 |
| Processing resolution | 32 x 32 |
| Original intensity | 0-16 |
| Normalized intensity | 0-255 |
| Input format | RGB PNG |
| Expected outputs | 4000 |

The input dataset is generated locally using Scikit-learn.

The preparation script normalizes the intensity values, resizes
images with bilinear interpolation and converts them to RGB.

No external CIFAR-10 dataset download is required.

Dataset documentation:

https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html

## System Architecture

```mermaid
flowchart TD
    A[Digits Dataset] --> B[Dataset Preparation]
    B --> C[OpenCV Image Loading]
    C --> D[Batch Formation]
    D --> E[CPU Reference]
    D --> F[CUDA GPU Processing]
    F --> G[Grayscale]
    G --> H[Gaussian Blur]
    H --> I[Sobel Edges]
    G --> J[Thresholding]
    I --> K[GPU Results]
    J --> K
    G --> K
    H --> K
    E --> L[Pixel Comparison]
    K --> L
    L --> M[Save PNG Images]
    M --> N[Independent NumPy Validation]
    L --> O[Performance Reports]
    O --> P[Visualization]
```

## Algorithms

### 1. RGB to Grayscale

The grayscale kernel uses integer luminance arithmetic:

Y = (77R + 150G + 29B + 128) / 256

Each CUDA thread processes a pixel independently.

### 2. Gaussian Blur

The Gaussian filter uses the following convolution matrix:

```
1 2 1
2 4 2
1 2 1
```

The normalization factor is 16. Convolution weights are stored
in GPU constant memory. Image boundaries use replicated padding.

### 3. Sobel Edge Detection

The Sobel operator calculates horizontal and vertical gradients
on the Gaussian-blurred image.

```
Gx:
-1 0 1
-2 0 2
-1 0 1

Gy:
-1 -2 -1
 0  0  0
 1  2  1
```

The output is min(255, abs(Gx) + abs(Gy)).

### 4. Binary Thresholding

Pixels greater than or equal to the threshold become 255.
Pixels below the threshold become zero.

The default threshold is 128.

## CUDA Implementation

The application implements four GPU kernels:

- GrayscaleKernel
- GaussianBlurKernel
- SobelKernel
- ThresholdKernel

It uses a one-dimensional grid and one thread per pixel.

RAII-based GPU memory allocation automatically releases device
buffers and CUDA event resources.

CUDA error checking is performed after runtime operations and
kernel launches.

CUDA events measure kernel execution time. C++ Chrono measures
CPU computation and the total GPU processing function time.

## Default Execution Configuration

| Parameter | Value |
|---|---:|
| Input images | 1000 |
| Batch size | 100 |
| Batches | 10 |
| Threads per block | 256 |
| Pixels per image | 1024 |
| Pixels per batch | 102400 |
| Blocks per full batch | 400 |
| CUDA kernels | 4 |
| Output images | 4000 |

## Folder Structure

```
CUDA-at-Scale-Independent-Project/
├── README.md
├── LICENSE
├── Makefile
├── run.sh
├── requirements.txt
├── .gitignore
├── src/
│   ├── main.cu
│   ├── image_processing.cu
│   ├── image_processing.h
│   ├── cpu_processing.cpp
│   └── cpu_processing.h
├── scripts/
│   ├── download_dataset.py
│   ├── benchmark.py
│   └── visualize_results.py
├── tests/
│   └── validate_output.py
├── dataset/images/
├── output/
│   ├── grayscale/
│   ├── gaussian_blur/
│   ├── sobel_edges/
│   └── threshold/
└── results/
```

Dataset, output and results directories are populated during execution.

## System Requirements

- NVIDIA CUDA-compatible GPU
- Compatible NVIDIA driver and CUDA Toolkit
- C++17-compatible host compiler
- OpenCV development libraries
- GNU Make
- Python 3

The build scripts target Linux, Google Colab and WSL Ubuntu.

## Installation

```bash
git clone https://github.com/Jeyaarikaran/CUDA-at-Scale-Independent-Project.git

cd CUDA-at-Scale-Independent-Project

nvidia-smi
nvcc --version

sudo apt-get update
sudo apt-get install -y libopencv-dev pkg-config make build-essential

python3 -m pip install -r requirements.txt
```

In Google Colab, omit sudo.

## Google Colab Execution

Enable an NVIDIA GPU using Runtime > Change runtime type.

After the complete source code is uploaded to GitHub:

```python
!git clone https://github.com/Jeyaarikaran/CUDA-at-Scale-Independent-Project.git
%cd CUDA-at-Scale-Independent-Project

!nvidia-smi
!nvcc --version

!apt-get update -qq
!apt-get install -y -qq libopencv-dev pkg-config make build-essential

%pip install -r requirements.txt

import subprocess
subprocess.run(["bash", "run.sh"], check=True)
```

## Manual Execution

```bash
python3 scripts/download_dataset.py --limit 1000

make clean
make build

./image_processor     --input dataset/images     --output output     --results results     --operation all     --batch-size 100     --threads 256     --threshold 128     --limit 1000     --benchmark
```

The automated run.sh workflow also saves GPU, compilation and
execution logs.

## Command-Line Interface

| Argument | Default |
|---|---|
| --input | dataset/images |
| --output | output |
| --results | results |
| --operation | all |
| --batch-size | 100 |
| --threads | 256 |
| --threshold | 128 |
| --limit | 1000 |
| --benchmark | Timing enabled by default |
| --help | Display arguments |

Only the complete four-operation pipeline is supported.

## Performance Evaluation

CPU time measures sequential CPU computation.

GPU kernel time measures execution of the four kernels using
CUDA events.

GPU total time includes GPU memory allocations, memory transfers,
kernel execution, output buffer preparation and resource cleanup.

Disk input/output and correctness comparison are excluded from
the reported CPU and GPU computation timings.

GPU Speedup = CPU time / GPU total time

GPU throughput = images / GPU total time in seconds

GPU speedup is not assumed. Actual measurements depend on the
hardware, batch size, memory transfers and kernel launch overhead.

## Scalability Benchmarking

```bash
python3 scripts/benchmark.py
```

The benchmark measures 100, 250, 500 and 1,000 image workloads.

Each workload has an independent results directory.

Main execution results are preserved.

Benchmark measurements are saved in:

- results/benchmarks/summary.csv
- results/scalability_chart.png

## Correctness Validation

```bash
python3 tests/validate_output.py
```

The C++ application compares CPU and GPU output pixels.

The Python validation script independently calculates the expected
results using NumPy and verifies every saved output image.

Expected successful validation format:

```
Input images: 1000
Output images: 4000
C++ CPU/GPU mismatches: 0
Independent NumPy mismatches: 0
FINAL VALIDATION: PASS
```

This is an expected result, not a completed experimental measurement.

## Output Images

| Operation | Expected outputs |
|---|---:|
| Grayscale | 1000 |
| Gaussian Blur | 1000 |
| Sobel Edges | 1000 |
| Thresholding | 1000 |
| Total | 4000 |

## Visualization

```bash
python3 scripts/visualize_results.py
```

### Image Comparison

![Image Comparison](results/image_comparison.png)

### CPU vs GPU Performance

![Performance Chart](results/performance_chart.png)

### Scalability

![Scalability Chart](results/scalability_chart.png)

These figures become available after successful execution and
uploading the actual generated results.

## Execution Evidence

The following files are generated:

- results/build_log.txt
- results/execution_log.txt
- results/nvidia_smi.txt
- results/cuda_version.txt
- results/gpu_information.txt
- results/dataset_information.txt
- results/performance_results.csv
- results/validation.txt
- results/performance_chart.png
- results/image_comparison.png
- results/scalability_chart.png
- results/benchmarks/summary.csv

## Experimental Results

| Metric | Recorded result |
|---|---|
| GPU model | Pending execution |
| CUDA version | Pending execution |
| Images processed | Pending execution |
| CPU execution time | Pending measurement |
| GPU kernel time | Pending measurement |
| GPU total time | Pending measurement |
| Speedup | Pending measurement |
| Pixel mismatches | Pending validation |

Update this section with actual measured results after GPU execution.

## Technical Challenges

- Image boundary handling.
- CUDA memory management.
- Batch indexing across multiple images.
- CPU and GPU arithmetic consistency.
- Accurate performance measurement.
- Independent output validation.

## Limitations

The implementation processes fixed-size 32 x 32 images.

The dataset contains grayscale digits converted to RGB and does
not fully evaluate natural color photographs.

GPU overhead may dominate execution time for small images.

The implementation uses a single GPU and the default CUDA stream.

The automated workflow and validation use 1,000 input images
with a threshold of 128.

Use separate output and result directories for custom experiments.

## Future Enhancements

- Shared memory tiling
- CUDA streams
- Pinned host memory
- Asynchronous memory transfers
- Persistent GPU memory buffers
- Multi-GPU processing
- High-resolution images
- Repeated statistical benchmarking
- NVIDIA NPP comparison
- Nsight performance profiling

## Learning Outcomes

The project is intended to develop practical understanding of CUDA
parallel computing, GPU memory management, constant memory, image
convolution, performance benchmarking and output correctness.

Record personal experimental observations after running the project.

## Troubleshooting

| Problem | Solution |
|---|---|
| nvidia-smi missing | Enable GPU runtime |
| nvcc missing | Install or locate CUDA Toolkit |
| OpenCV missing | Install libopencv-dev and pkg-config |
| Compilation failed | Inspect results/build_log.txt |
| Execution failed | Inspect results/execution_log.txt |
| Insufficient images | Execute dataset preparation |
| GPU out of memory | Reduce batch size |
| Validation failed | Investigate pixel mismatches |
| Stale output images | Use a fresh output directory |

## Assignment Rubric Coverage

| Category | Maximum marks |
|---|---:|
| Code Repository | 50 |
| Proof of Execution | 25 |
| Project Description | 25 |
| Total | 100 |

Actual grading depends on successful execution, code quality,
complete evidence and peer evaluation.

## References

- https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- https://docs.nvidia.com/cuda/cuda-runtime-api/
- https://docs.opencv.org/
- https://scikit-learn.org/
- https://numpy.org/doc/

## Repository

https://github.com/Jeyaarikaran/CUDA-at-Scale-Independent-Project

## License

MIT License. See LICENSE for details.

## Conclusion

This project provides a reproducible implementation of GPU-based
batch image processing with CUDA kernels, CPU benchmarking and
independent correctness validation.

Final conclusions must be based on actual GPU measurements and
verified output images.
