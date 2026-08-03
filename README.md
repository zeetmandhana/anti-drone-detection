# AI-Based Anti-Drone Detection System

Real-time drone detection, tracking, and lock-on system built with **YOLOv8m**, deployed on an
**NVIDIA Jetson Orin Nano** with a **TensorRT FP16** engine running at **~46 FPS**.

> **About this repository.** This is a public write-up documenting the project — its design,
> methodology, and measured results. The source code and trained model weights are **not included
> here** and are kept private. If you'd like to discuss the implementation or arrange access,
> please get in touch (see [Contact](#contact)).

<p align="center">
  <img src="assets/demo_outputs/demo.gif" width="80%" alt="Live drone detection and tracking demo"/>
</p>

<p align="center">
  <img src="assets/demo_outputs/birds_and_drone.jpg" width="45%" alt="Drone detected among birds"/>
  <img src="assets/demo_outputs/birds_rejected.jpg" width="45%" alt="Birds correctly classified, not flagged as drones"/>
</p>

## Highlights

| Metric | Value |
|---|---|
| mAP@50 (validation) | **96.0%** |
| Precision / Recall | **94.1% / 92.7%** |
| mAP@50–95 | **80.3%** |
| Jetson Orin Nano, TensorRT FP16 @ 640px | **45.9 FPS (21.8 ms/frame)** |
| Jetson PyTorch baseline @ 640px | 20.6 FPS (3.4× speedup via TensorRT + max clocks) |

- **3-class model (drone / bird / unknown object)** — birds are the #1 false-alarm source for
  anti-drone systems, so the model is explicitly trained to tell them apart rather than just
  detecting "flying things".
- **Detect → Track → Lock pipeline** — YOLO finds the drone, a lightweight OpenCV tracker
  (CSRT / ByteTrack) follows it cheaply, a Kalman filter smooths and predicts the trajectory,
  and YOLO periodically re-confirms the lock so the tracker can't drift.
- **Edge deployment** — full CUDA + TensorRT deployment on a 15 W embedded board, benchmarked
  end-to-end (preprocessing + inference + postprocessing).

## How it works

```
Camera frame
     │
     ▼
YOLOv8m detector (best.pt / best.engine)     drone / bird / unknown boxes
     │  drone found above confidence threshold
     ▼
Tracker lock-on (CSRT or ByteTrack)          cheap frame-to-frame following
     │
     ▼
Kalman filter                                smoothed position + next-position prediction
     │
     ▼
Status logic                                 LOCKED / APPROACHING / LOCK LOST → alert
```

The box-area growth check flags an **approaching** drone; two independent failure counters
(tracker misses and YOLO re-check misses) release the lock and return to search mode.

## Why three classes

Most "detect a flying object" models fire on anything airborne, and in the field the overwhelming
majority of those alerts are **birds**. Training a dedicated `bird` class alongside `drone` (and an
`unknown object` catch-all) lets the detector actively reject birds instead of raising false alarms,
which is what makes the system usable outdoors. The two annotated stills above show the model
locking onto a drone while leaving nearby birds unflagged.

## Model & training

- **Architecture:** YOLOv8m (25.9 M parameters), fine-tuned from COCO-pretrained weights
- **Data:** custom 3-class dataset (drone / bird / unknown object), YOLO format, curated via Roboflow
- **Training config:** 70 epochs, image size 800, batch 16, AdamW optimizer (lr 0.001), Google Colab GPU
- **Result:** 96.0% mAP@50 on the validation split

## Edge deployment & benchmarks (Jetson Orin Nano)

The trained model was deployed to an NVIDIA Jetson Orin Nano (JetPack 6.0, CUDA 12.2, TensorRT 8.6)
and optimized for real-time inference:

1. Export the trained YOLOv8m weights to a **TensorRT FP16 engine** at 640 px.
2. Lock the board to maximum clocks with `jetson_clocks`.
3. Benchmark end-to-end (preprocessing + inference + postprocessing), averaged over 50–100 runs
   after warm-up.

| Configuration | Latency | FPS |
|---|---|---|
| PyTorch FP32, 800 px | 74.2 ms | 13.5 |
| PyTorch FP32, 640 px | 48.6 ms | 20.6 |
| TensorRT FP16, 640 px | 40.0 ms | 25.0 |
| TensorRT FP16, 640 px + `jetson_clocks` | **21.8 ms** | **45.9** |

*All numbers measured end-to-end on the Orin Nano in 15 W mode.* Moving from the PyTorch FP32
baseline to a TensorRT FP16 engine with maximum clocks delivered a **3.4× throughput improvement**
on the same hardware.

## Technology stack

- **Detection:** Ultralytics YOLOv8
- **Tracking:** OpenCV (CSRT) and ByteTrack, with a Kalman filter for trajectory smoothing
- **Edge runtime:** NVIDIA CUDA + TensorRT (FP16) on Jetson Orin Nano
- **Language:** Python

## Repository contents

This repository holds the project documentation and demo media only:

```
README.md                     this write-up
assets/demo_outputs/          annotated demo images, demo GIF, and demo videos
```

The application source code (detection, tracking, lock-on pipeline, and Jetson export/benchmark
tooling) and the trained model weights are maintained privately and are not published here.

## Contact

**Zeet Mandhana** — IIT Mandi

Interested in the implementation, the dataset, or a live demo? Feel free to reach out.
