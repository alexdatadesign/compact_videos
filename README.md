# 🎥 Compact Videos: Intelligent GPU-Accelerated Summarization

A high-performance video processing pipeline designed to strip "dead air" from security footage while maintaining data integrity through high-speed object detection and intelligent motion filtering.

## 🚀 The Mission
Modern security cameras generate terabytes of data, 99% of which is static. This tool uses **GPU-accelerated deep learning** to identify relevant events (people, cars, trucks) and extract only the meaningful segments into a compact summary—without the overhead of re-encoding.

---

## 🛠 Features

- **⚡ Blazing Fast Decoding**: Uses `torchcodec` for GPU-native video decoding, bypassing traditional CPU bottlenecks.
- **🧠 AI-Powered Detection**: Supports **YOLOv8/11** and **RT-DETR** for precise object identification.
- **🛡 Intelligent Motion Masking**: Uses a secondary PyTorch-native motion filter to distinguish between moving vehicles and parked cars, drastically reducing false positives.
- **🆔 Cross-Video ReID**: Features an integrated SQLite-backed ReID (Re-Identification) system using MobileNetV3 to track unique objects across multiple files.
- **✂️ Zero-Loss Extraction**: Segments are extracted using FFmpeg `stream copy`. This means **no quality loss** and near-instant processing once analysis is complete.

---

## 📊 Pipeline Visualization

```mermaid
graph TD
    A[Source Video] -->|torchcodec GPU| B(Frame Batching)
    B --> C{Detection Engine}
    C -->|YOLO / RT-DETR| D[Object Candidates]
    B -->|PyTorch Tensor| E[Motion Masking]
    D & E --> F{Validation Logic}
    F -->|Moving Target| G[Event Recording]
    F -->|Static Object| H[Filtered Out]
    G --> I[ReID Embedding]
    I -->|MobileNetV3| J[(SQLite Index)]
    G --> K[FFmpeg Stream Copy]
    K --> L[Compact .mkv]
```

---

## 🏎 Performance Benefits

| Feature | Impact | Benefit |
| :--- | :--- | :--- |
| **GPU Decoding** | 10-20x speedup over CPU | Processes high-res streams at 500+ FPS. |
| **Batched Inference** | Maximizes GPU utilization | Detection runs on 16+ frames simultaneously. |
| **Stream Copy** | No re-encoding | Output generation takes seconds, not hours. |
| **SQL Indexing** | Efficient Metadata | Instant lookup for "Who have we seen before?". |

---

## 💻 Developer Setup

### Prerequisites
- Python 3.10+
- NVIDIA GPU with CUDA (recommended)
- FFmpeg

### Quick Start
```bash
# Clone the repo
git clone https://github.com/alexdatadesign/compact_videos.git
cd compact_videos

# Create and activate a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Usage Examples

**Basic Summarization:**
```bash
python compact_videos_reid.py --input ./footage --output-dir ./summary --model yolo11n.pt
```

**Advanced ReID & Optimization:**
```bash
python compact_videos_reid.py \
  --input big_file.mkv \
  --reid \
  --tensorrt \
  --batch-size 32 \
  --motion-threshold 0.05
```

---

## 📂 Project Structure

- `compact_videos_reid.py`: The heart of the pipeline.
- `count_db_entries.py`: Utility to monitor your ReID database growth.
- `LICENSE`: MIT License.

---

## 📜 License
This project is licensed under the **MIT License**.
