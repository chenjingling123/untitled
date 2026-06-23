# untitled

Qt 6 desktop application built with CMake.

## Requirements

- Qt 6 with Widgets and SQL modules
- CMake 3.16 or newer
- C++17 compiler
- ONNX Runtime installed at `C:/onnxruntime` or configured through `ORT_DIR`

## Build

```powershell
cmake -S . -B build -DORT_DIR="C:/onnxruntime"
cmake --build build
```
