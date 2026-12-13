The idea here is to incrementally build a complete perception system through 4 stages.


```mermaid
flowchart TD
    A["0 · Multi-sensor geometry"]
    B["1 · 3D vehicle tracking"]
    C["2 · LiDAR object detection"]
    D["3 · Semantic segmentation"]
    E["4 · Camera and radar fusion"]

    A --> B
    B --> C
    A --> D
    C --> E
    D --> E
```

| Milestone | Objective |
|---|---|
| **0. Multi-sensor geometry** | Establish mathematical foundations through coordinate transformations, calibration, temporal alignment, BEV generation and 3D bounding box projection. |
| **1. 3D vehicle tracking** | Implement tracking using precomputed detections, Kalman filters and data association. Investigate identity preservation under missing detections. |
| **2. LiDAR object detection** | Build a LiDAR detection pipeline, integrate it with the tracker and evaluate how detection quality affects tracking performance. |
| **3. Semantic segmentation** | Develop deep learning and image understanding skills, incorporating semantic information to provide environmental context. |
| **4. Multimodal sensor fusion** | Combine camera, LiDAR and radar measurements to investigate improvements in tracking accuracy and robustness. |
