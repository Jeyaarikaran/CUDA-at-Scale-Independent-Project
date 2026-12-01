# CUDA at Scale – Independent Project

## GPU-Accelerated High-Performance Batch Image Processing Using NVIDIA CUDA

![CUDA](https://img.shields.io/badge/NVIDIA-CUDA-76B900?style=for-the-badge&logo=nvidia)
![C++](https://img.shields.io/badge/C++-17-00599C?style=for-the-badge&logo=cplusplus)
![Python](https://img.shields.io/badge/Python-3-3776AB?style=for-the-badge&logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-Image_Processing-red?style=for-the-badge&logo=opencv)
![Google Colab](https://img.shields.io/badge/Google-Colab-F9AB00?style=for-the-badge&logo=googlecolab)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

---

## 1. Project Overview

This project implements a GPU-accelerated batch image processing system using NVIDIA CUDA C++, OpenCV and Python.

The system is designed to process 1,000 handwritten digit images in a single program execution using custom CUDA kernels for grayscale conversion, Gaussian blurring, Sobel edge detection and binary thresholding.

The implementation demonstrates GPU parallel computing, device memory management, constant memory, thread organization, batch processing, CUDA event timing and computational correctness verification.

A sequential CPU reference implementation is included to evaluate GPU performance and verify pixel-level accuracy. An independent NumPy-based validation system additionally checks the actual saved output images.

The project was designed for the CUDA at Scale Independent Project assignment.

---

## 2. Aim

To design and implement a scalable GPU-accelerated image processing application using custom CUDA kernels and evaluate its computational performance, output correctness and scalability against a CPU reference implementation.

## 3. Project Objectives

- Implement image processing algorithms using NVIDIA CUDA.
- Process hundreds of input images in a single execution.
- Implement efficient GPU memory allocation and automatic resource management.
- Demonstrate the use of CUDA constant memory.
- Develop configurable command-line interfaces.
- Measure CPU execution time and GPU execution time.
- Evaluate kernel-only and total GPU processing times.
- Validate CPU and GPU output pixels.
- Independently validate saved images using NumPy.
- Generate reproducible performance reports and visualizations.
- Investigate GPU scalability across different workload sizes.

---

## 4. Key Features

| Feature | Description |
|---|---|
| CUDA parallel computing | Custom GPU kernels execute image operations |
| Batch processing | Multiple images are processed together |
| Grayscale conversion | Converts RGB images into intensity images |
| Gaussian blur | Reduces image noise using convolution |
| Sobel edge detection | Detects intensity gradients and boundaries |
| Binary thresholding | Segments pixels using an intensity threshold |
| Constant memory | Stores Gaussian and Sobel kernel weights |
| RAII memory management | Automatically releases GPU resources |
| CUDA events | Measures GPU kernel execution time |
| CPU benchmarking | Measures sequential CPU computation time |
| Independent validation | NumPy verifies saved GPU images |
| CLI configuration | Supports configurable workloads and GPU settings |
| Automated execution | Makefile and shell script simplify execution |
| Scalability analysis | Compares multiple dataset sizes |
| Visualization | Generates performance and image comparison charts |

---

## 5. Dataset Description

The project uses the Scikit-learn Handwritten Digits dataset, a publicly available dataset of handwritten numerical characters.

### Dataset specifications

| Attribute | Value |
|---|---|
| Dataset name | Handwritten Digits |
| Dataset provider | Scikit-learn |
| Available images | 1,797 |
| Selected images | 1,000 |
| Number of classes | 10 |
| Original image dimensions | 8 × 8 pixels |
| Processing dimensions | 32 × 32 pixels |
| Original intensity range | 0–16 |
| Normalized intensity range | 0–255 |
| Processing color format | RGB |
| Input file format | PNG |
| Expected output images | 4,000 |

Dataset reference:

https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html

### Dataset preparation

The dataset preparation script performs the following operations:

1. Loads the dataset bundled with Scikit-learn.
2. Selects the first 1,000 input images deterministically.
3. Normalizes pixel intensities from 0–16 to 0–255.
4. Resizes images from 8 × 8 to 32 × 32 using bilinear interpolation.
5. Converts grayscale images into three-channel RGB images.
6. Saves the images as PNG files.

The dataset is generated locally after installing Scikit-learn. A separate CIFAR-10 or MNIST archive download is not required.

The project uses the images for computational image processing rather than machine learning classification. Dataset labels are not required.

---

## 6. System Architecture

```mermaid
flowchart TD
    A[Scikit-learn Digits Dataset] --> B[Dataset Preparation]
    B --> C[OpenCV Image Loading]
    C --> D[Batch Formation]
    D --> E[CPU Reference Processing]
    D --> F[Host-to-Device Transfer]
    F --> G[CUDA Grayscale Kernel]
    G --> H[CUDA Gaussian Blur Kernel]
    H --> I[CUDA Sobel Kernel]
    G --> J[CUDA Threshold Kernel]
    G --> K[Device-to-Host Transfer]
    H --> K
    I --> K
    J --> K
    K --> L[CPU and GPU Comparison]
    E --> L
    L --> M[Save Processed Images]
    M --> N[Independent NumPy Validation]
    L --> O[Performance Reports]
    O --> P[Performance Charts]
    N --> Q[Validation Report]
```

### Host-side processing

The CPU manages:

- Dataset preparation.
- Input image loading.
- RGB format conversion.
- Batch formation.
- CUDA kernel invocation.
- CPU reference computation.
- Performance measurements.
- Output validation.
- Image and report generation.

### Device-side processing

The GPU performs:

- RGB-to-grayscale conversion.
- Gaussian convolution.
- Sobel gradient calculation.
- Binary thresholding.
- Parallel pixel processing.

---

## 7. Image Processing Algorithms

### 7.1 RGB to Grayscale Conversion

Grayscale conversion reduces three-channel RGB images into single-channel intensity images.

The implementation uses integer arithmetic to approximate the standard luminance equation:

Y = (77R + 150G + 29B + 128) / 256

Each CUDA thread processes one pixel independently.

### 7.2 Gaussian Blur

Gaussian blur reduces image noise using a weighted 3 × 3 convolution matrix.

```text
1  2  1
2  4  2
1  2  1
```

The normalization factor is 16.

The GPU stores the one-dimensional weights [1, 2, 1] in constant memory and constructs the two-dimensional convolution weights through multiplication.

Boundary pixels use replicated-edge sampling to prevent invalid memory access.

### 7.3 Sobel Edge Detection

The Sobel operator identifies horizontal and vertical intensity gradients.

Horizontal gradient matrix:

```text
-1   0   1
-2   0   2
-1   0   1
```

Vertical gradient matrix:

```text
-1  -2  -1
 0   0   0
 1   2   1
```

The gradient magnitude is calculated as:

G = min(255, |Gx| + |Gy|)

The Sobel operation is applied to the Gaussian-blurred image.

### 7.4 Binary Thresholding

Binary thresholding converts grayscale pixel values into two intensity levels.

- Pixels greater than or equal to the threshold become 255.
- Pixels below the threshold become 0.

The default threshold is 128.

Thresholding is performed on the grayscale image.

---

## 8. CUDA Implementation

The project implements four custom CUDA kernels:

| Kernel | Responsibility |
|---|---|
| GrayscaleKernel | RGB-to-grayscale conversion |
| GaussianBlurKernel | Gaussian convolution |
| SobelKernel | Horizontal and vertical gradient calculation |
| ThresholdKernel | Binary image segmentation |

### CUDA thread organization

A one-dimensional CUDA grid is used. Each thread processes one pixel within the current image batch.

The default number of threads per block is 256.

The number of blocks is calculated using ceiling division:

```cpp
blocks = (total_pixels + threads - 1) / threads;
```

Boundary checks prevent threads from accessing pixels outside the allocated memory.

### GPU memory management

The CUDA implementation uses automatic resource management based on RAII, or Resource Acquisition Is Initialization.

GPU buffers are allocated through cudaMalloc and released through cudaFree when their associated C++ objects leave scope.

This reduces the risk of memory leaks during normal execution and exception handling.

### CUDA constant memory

The convolution weights are stored in constant memory.

```cpp
__constant__ int kWeights[3] = {1, 2, 1};
```

These weights are reused during Gaussian filtering and Sobel edge detection.

### CUDA synchronization

CUDA operations are issued in the default stream, preserving kernel dependency order.

CUDA event synchronization ensures that kernel execution is complete before timing results are recorded.

### Error handling

CUDA runtime calls and kernel launches are checked for errors. Compilation, execution and validation failures result in nonzero exit codes.

---

## 9. Batch Processing Strategy

Instead of executing the complete application separately for every image, the implementation groups multiple images into batches.

Default configuration:

| Parameter | Value |
|---|---:|
| Total input images | 1,000 |
| Images per batch | 100 |
| Number of batches | 10 |
| Threads per block | 256 |
| Pixels per image | 1,024 |
| Pixels per full batch | 102,400 |
| CUDA blocks per full batch | 400 |
| Kernels per batch | 4 |
| Total kernel launches excluding warm-up | 40 |
| Expected output images | 4,000 |

Batch processing reduces the number of kernel launches compared with processing each image individually and enables a larger number of pixels to be processed together.

---

## 10. Project Folder Structure

```text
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
├── dataset/
│   └── images/
├── output/
│   ├── grayscale/
│   ├── gaussian_blur/
│   ├── sobel_edges/
│   └── threshold/
└── results/
    ├── build_log.txt
    ├── execution_log.txt
    ├── gpu_information.txt
    ├── nvidia_smi.txt
    ├── cuda_version.txt
    ├── dataset_information.txt
    ├── performance_results.csv
    ├── performance_chart.png
    ├── image_comparison.png
    ├── validation.txt
    ├── scalability_chart.png
    └── benchmarks/
        └── summary.csv
```

The dataset, output and results directories are generated during execution.

---

## 11. System Requirements

### Hardware requirements

- CUDA-compatible NVIDIA GPU.
- Sufficient GPU memory for image batch processing.
- CPU and RAM suitable for reference processing.

### Software requirements

- NVIDIA CUDA Toolkit.
- NVIDIA GPU driver compatible with the CUDA Toolkit.
- C++17-compatible host compiler.
- GNU Make.
- OpenCV development libraries.
- Python 3.
- NumPy.
- Pandas.
- Matplotlib.
- Pillow.
- Scikit-learn.

### Supported environments

- Google Colab GPU runtime.
- Linux-based Jupyter Notebook.
- Ubuntu with NVIDIA CUDA installed.
- Windows Subsystem for Linux with compatible GPU support.

The provided Makefile and shell script target Linux environments.

---

## 12. Installation

Clone the repository:

```bash
git clone https://github.com/Jeyaarikaran/CUDA-at-Scale-Independent-Project.git
```

Navigate to the project:

```bash
cd CUDA-at-Scale-Independent-Project
```

Verify CUDA availability:

```bash
nvidia-smi
nvcc --version
```

Install system dependencies on Ubuntu:

```bash
sudo apt-get update
sudo apt-get install -y libopencv-dev pkg-config make build-essential
```

In Google Colab, omit sudo if running as root.

Install Python libraries:

```bash
python3 -m pip install -r requirements.txt
```

---

## 13. Google Colab Execution

Open Google Colab:

https://colab.research.google.com/

Enable an NVIDIA GPU under:

Runtime → Change runtime type → Hardware accelerator → T4 GPU.

Run the following notebook cells.

### Cell 1: Verify GPU

```python
!nvidia-smi
!nvcc --version
```

### Cell 2: Clone repository

```python
!git clone https://github.com/Jeyaarikaran/CUDA-at-Scale-Independent-Project.git
```

### Cell 3: Navigate to project

```python
%cd /content/CUDA-at-Scale-Independent-Project
```

### Cell 4: Install system dependencies

```python
!apt-get update -qq
!apt-get install -y -qq libopencv-dev pkg-config make build-essential
```

### Cell 5: Install Python dependencies

```python
%pip install -r requirements.txt
```

### Cell 6: Execute the complete project

```python
import subprocess

subprocess.run(
    ["bash", "run.sh"],
    check=True
)
```

This command automatically prepares the dataset, compiles the CUDA source code, executes the image processing kernels, validates the results and generates visualizations.

---

## 14. Manual Compilation and Execution

Prepare the dataset:

```bash
python3 scripts/download_dataset.py --limit 1000
```

Clean previous builds:

```bash
make clean
```

Compile the application:

```bash
make build
```

Run the complete application:

```bash
./image_processor \
    --input dataset/images \
    --output output \
    --results results \
    --operation all \
    --batch-size 100 \
    --threads 256 \
    --threshold 128 \
    --limit 1000 \
    --benchmark
```

The automated run.sh workflow is recommended because it also saves the compilation and execution logs.

---

## 15. Command-Line Arguments

| Argument | Description | Default |
|---|---|---|
| --input | Input image directory | dataset/images |
| --output | Output image directory | output |
| --results | Performance report directory | results |
| --operation | Processing mode | all |
| --batch-size | Images per batch | 100 |
| --threads | CUDA threads per block | 256 |
| --threshold | Binary intensity threshold | 128 |
| --limit | Number of input images | 1000 |
| --benchmark | Enables compatibility with benchmark commands | Timing already enabled |
| --help | Displays supported arguments | None |

The current implementation supports the complete four-operation pipeline. Individual operation selection is not implemented.

Use separate input, output and result directories when experimenting with different dataset sizes to avoid mixing old and new files.

---

## 16. CPU and GPU Performance Evaluation

The project measures three primary execution-time metrics.

### CPU execution time

The time required to process each image batch using the sequential CPU reference implementation.

### GPU kernel execution time

The time recorded by CUDA events for the four CUDA kernels.

### GPU total processing time

The measured GPU processing function time, including device memory allocation, transfers, kernel execution, output buffer preparation and resource cleanup.

Disk image loading, PNG writing and correctness comparison are excluded from the reported CPU and GPU computation timings.

### GPU speedup

GPU Speedup = CPU Execution Time / GPU Total Processing Time

A speedup greater than one indicates that measured GPU processing was faster than CPU processing.

A speedup below one indicates that measured GPU processing was slower for the selected workload.

### GPU throughput

GPU Throughput = Number of Processed Images / GPU Processing Time in Seconds

The throughput value represents measured GPU processing performance, not complete application throughput including disk input and output.

---

## 17. Scalability Benchmarking

Run the following command:

```bash
python3 scripts/benchmark.py
```

The benchmark evaluates four independent workloads:

| Experiment | Images |
|---|---:|
| Experiment 1 | 100 |
| Experiment 2 | 250 |
| Experiment 3 | 500 |
| Experiment 4 | 1000 |

The following files are generated:

```text
results/benchmarks/summary.csv
results/scalability_chart.png
```

Each workload retains its own performance report, execution log and processed images.

The main execution report remains unchanged.

These experiments measure workload scaling for the selected GPU, batch size and thread configuration. They are single-run measurements rather than a statistical performance study.

---

## 18. Output Validation

The project uses two levels of correctness validation.

### Level 1: CPU/GPU comparison

The CUDA C++ application computes the four image transformations on the CPU and GPU and compares each output pixel.

The target number of mismatched pixels is zero.

### Level 2: Independent NumPy verification

The Python validation script independently calculates expected output images using NumPy and compares them against the saved PNG outputs.

It additionally verifies:

- Processed input count.
- Output filenames.
- Output image count.
- Image dimensions.
- Grayscale output format.
- File readability.
- Performance report validity.
- CPU/GPU mismatch count.

Run validation:

```bash
python3 tests/validate_output.py
```

Expected validation report after successful execution:

```text
Input images: 1000
Output images: 4000
C++ CPU/GPU mismatches: 0
Independent NumPy mismatches: 0
Image integrity: PASS
FINAL VALIDATION: PASS
```

This is the expected success format, not a recorded experimental result.

---

## 19. Output Images

The application generates four processed images for each input image.

| Output category | Expected images |
|---|---:|
| Grayscale | 1000 |
| Gaussian blur | 1000 |
| Sobel edge detection | 1000 |
| Binary thresholding | 1000 |
| Total | 4000 |

The output images are stored in separate directories for each image processing operation.

---

## 20. Result Visualizations

Run:

```bash
python3 scripts/visualize_results.py
```

### Original and processed image comparison

The following visualization becomes available after successful execution:

![Image Processing Comparison](results/image_comparison.png)

### CPU vs GPU performance comparison

![Performance Comparison](results/performance_chart.png)

### Scalability analysis

![Scalability Analysis](results/scalability_chart.png)

The images above are generated by the project and become visible in GitHub after the actual result files are committed.

---

## 21. Experimental Results

The project generates actual performance measurements during execution.

| Metric | Recorded result |
|---|---|
| NVIDIA GPU model | Pending GPU execution |
| CUDA Toolkit version | Pending GPU execution |
| Processed input images | Pending validation |
| Generated output images | Pending validation |
| CPU execution time | Pending measurement |
| GPU kernel execution time | Pending measurement |
| GPU total processing time | Pending measurement |
| GPU speedup | Pending measurement |
| Independent pixel mismatches | Pending validation |

Replace this table with actual measured results after successfully executing the project.

Raw performance measurements are stored in:

```text
results/performance_results.csv
results/benchmarks/summary.csv
```

No simulated or fabricated performance values are used as experimental evidence.

---

## 22. Execution Evidence

The following files provide proof of actual project execution.

| File | Description |
|---|---|
| build_log.txt | CUDA compilation output |
| execution_log.txt | Batch processing execution output |
| nvidia_smi.txt | NVIDIA GPU information |
| gpu_information.txt | GPU device used by the program |
| cuda_version.txt | CUDA compiler version |
| dataset_information.txt | Dataset preparation information |
| performance_results.csv | Raw CPU and GPU timing measurements |
| validation.txt | CPU/GPU and independent output validation |
| performance_chart.png | Execution time comparison |
| image_comparison.png | Original and processed image comparison |
| scalability_chart.png | Workload scalability comparison |
| benchmarks/summary.csv | Benchmark timing and throughput |

All execution evidence must be generated in a real CUDA-enabled environment before submission.

---

## 23. Technical Challenges

The project addresses several technical challenges:

- Maintaining correct image boundaries during convolution.
- Preventing memory access outside allocated CUDA buffers.
- Preserving image boundaries when multiple images are grouped together.
- Managing GPU allocations and deallocations safely.
- Separating kernel-only execution time from total GPU processing time.
- Maintaining identical CPU and GPU arithmetic.
- Verifying actual saved image outputs.
- Avoiding unnecessary external dataset downloads.
- Supporting reproducible execution through automated build scripts.

After execution, document any additional challenges encountered and explain how they were resolved.

---

## 24. Limitations

The current project is designed for 32 × 32 images.

Although 1,000 images satisfy the assignment's requirement to process hundreds of small inputs, the dataset contains relatively small images. GPU transfer and kernel launch overhead may therefore dominate the execution time.

The original Handwritten Digits dataset contains grayscale images converted to RGB, so it does not provide a comprehensive evaluation of color transformations on natural RGB photographs.

The current implementation uses a single NVIDIA GPU and the default CUDA stream.

Shared-memory tiling, pinned host memory, asynchronous transfers, persistent GPU buffers and multi-GPU processing are not implemented.

---

## 25. Future Enhancements

Potential extensions include:

- Shared-memory tiled convolution.
- Pinned host memory allocation.
- CUDA streams and asynchronous memory transfers.
- Double-buffered image processing.
- Dynamic image resolution support.
- Multiple GPU execution.
- NVIDIA NPP library comparison.
- Automatic batch-size optimization.
- Repeated benchmark trials with statistical analysis.
- Nsight Systems and Nsight Compute profiling.
- High-resolution natural image datasets.
- Video frame processing.

---

## 26. Learning Outcomes

This project is intended to develop practical understanding of:

- GPU parallel programming.
- CUDA thread and block organization.
- GPU memory allocation.
- CUDA constant memory.
- Kernel synchronization.
- Image convolution.
- Batch processing.
- CPU and GPU performance measurement.
- Pixel-level correctness validation.
- Reproducible computational experiments.
- Technical documentation and version control.

Update this section with personal observations and lessons after completing the experiments.

---

## 27. Troubleshooting

| Error | Recommended solution |
|---|---|
| nvidia-smi not found | Enable a CUDA-compatible GPU runtime |
| nvcc not found | Check CUDA Toolkit installation and PATH |
| opencv4 not found | Install libopencv-dev and pkg-config |
| Makefile not found | Navigate to the repository root |
| Insufficient input images | Run the dataset preparation script |
| CUDA out of memory | Reduce the batch size |
| No kernel image available | Compile for the installed GPU architecture |
| Unexpected output images | Use a clean output directory |
| Validation failed | Inspect execution logs and mismatch counts |

Do not submit incomplete or failed execution results as successful output.

---

## 28. Assignment Rubric Coverage

| Assessment category | Maximum marks | Project implementation |
|---|---:|---|
| Code Repository | 50 | CUDA source code, CLI, README, Makefile and run.sh |
| Proof of Execution | 25 | GPU logs, processed images, performance measurements and validation |
| Project Description | 25 | Objectives, architecture, algorithms, results and learning outcomes |
| Total | 100 | Designed to address all rubric categories |

Actual marks depend on successful execution, repository completeness, code quality and peer evaluation.

---

## 29. References

- NVIDIA CUDA C++ Programming Guide: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- NVIDIA CUDA Runtime API: https://docs.nvidia.com/cuda/cuda-runtime-api/
- OpenCV Documentation: https://docs.opencv.org/
- Scikit-learn Handwritten Digits Dataset: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html
- NumPy Documentation: https://numpy.org/doc/
- Google C++ Style Guide: https://google.github.io/styleguide/cppguide.html

---

## 30. Repository

https://github.com/Jeyaarikaran/CUDA-at-Scale-Independent-Project

## 31. License

This project is distributed under the MIT License. See the LICENSE file for details.

## 32. Conclusion

This project presents a reproducible framework for GPU-accelerated batch image processing using NVIDIA CUDA. The implementation combines custom CUDA kernels, CPU reference algorithms, performance benchmarking and independent output validation.

The final experimental conclusions should be based on measured GPU performance, actual processed images and verified correctness results obtained during execution.
