# Computer Vision Collision Warning System

A computer-vision project for detecting road users and estimating their distance from a monocular camera. The project is being developed in phases, beginning with dataset preparation and image processing, then object detection and CNN-based depth estimation ,tracking ,time to collision estimation, till reaching the control logic.

> **Current status: Phase 3 — object detection and monocular depth/distance estimation.**
> The model and integration are experimental. Estimated distances must not be used for real-world safety decisions.

## Project flow

```mermaid
flowchart LR
    A["Driving image/video datasets"] --> B["Dataset preparation"]
    B --> C["Image quality processing"]
    C --> D["Object detection"]
    C --> E["CNN depth estimation"]
    D --> F["Estimate depth inside detection boxes"]
    E --> F
    F --> G["Per-object distance output"]
    G -. "Future Phase 4" .-> H["Tracking"]
    H -. "Future Phase 5" .-> I["Time-to-collision"]
    I -. "Future Phase 6" .-> J["Warning/decision logic"]
    J -. "Future Phase 7" .-> K["Video signals and overlays"]
    L["Future LiDAR dataset"] -. "Independent fusion version" .-> L["Sensor fusion"]
```

## Current phases

| Phase | Description | Status |
|---|---|---|
| 1 | Dataset preparation and sample assembly | Started |
| 2 | Image processing and quality metrics | Started |
| 3 | Object detection and monocular CNN depth estimation | **Current** |
| 4 | Tracking  | Planned |
| 5 | Time to collision | Planned |
| 6 | Decision and warning logic | Planned |
| 7 | Video overlays and signal output | Planned |
| 8 | Separate LiDAR/sensor-fusion version | Future extension |


## Repository layout

```text
.
├── data/                          # Local datasets and generated manifests
├── docs/
│   └── media/                     # Screenshots and demo videos for this README
├── runs/                          # Generated results and model checkpoints
├── scripts/
│   ├── prepare_Dataset_P1.py
│   ├── preprocess_images_P1.py
│   ├── object_detectionVid_P2.py
│   ├── split_kitti_selection_P3.py
│   ├── train_depth_CNN_P3.py
│   ├── test_depth_CNN_P3.py
│   └── depth_estimationVid_P3.py
├── src/
│   └── depth_model.py
├── requirements.txt
└── README.md
```

## Phase 1 — Dataset preparation

The project uses the [BDD100K dataset](https://www.kaggle.com/datasets/solesensei/solesensei_bdd100k) for road-scene object detection and image-processing experiments.

The dataset-preparation script selects a reproducible subset of images and creates a manifest. For an initial 100-image sample:

```bash
python scripts/prepare_Dataset_P1.py --limit 100 --seed 42
```

Check the script's `--help` if its command-line options differ:

```bash
python scripts/prepare_Dataset_P1.py --help
```

Keep the original dataset unchanged. Use separate raw and processed directories so results can be compared.

## Phase 2 — Image processing

The image-processing script evaluates input images for conditions such as low brightness, high brightness, low contrast, or blur. It applies suitable processing and records image-quality metrics, including PSNR and SSIM, before selecting whether to keep the processed or original image.

```bash
python scripts/preprocess_images_P1.py --help
```

Use the command-line options shown by `--help` to select the input and output directories. Review both the output images and metrics before scaling beyond the initial sample.

PSNR and SSIM measure similarity to the original image; they do not prove an image is perceptually or task-wise better. Treat them as supporting measurements alongside visual inspection.

## Phase 3 — Object detection and monocular depth

### Object detection

The detector identifies road users and produces bounding boxes, class labels, and confidence scores. The project uses YOLO-family weights; pretrained weights detect common COCO classes, while task-specific training or fine-tuning may improve performance on the project data.

See the detector script options:

```bash
python scripts/object_detectionVid_P2.py --help
```

### KITTI depth data

The current depth-estimation experiment uses the [KITTI depth selection archive](https://s3.eu-central-1.amazonaws.com/avg-kitti/data_depth_selection.zip). Extract it and locate the `val_selection_cropped` directory containing:

```text
val_selection_cropped/
├── image/
├── groundtruth_depth/
├── velodyne_raw/
└── intrinsics/
```

The RGB image and ground-truth depth map are paired files. KITTI depth PNGs are 16-bit: convert stored values to meters by dividing by **256**; zero-valued pixels are invalid/missing depth.

The anonymous test folders do not include ground-truth maps, so they cannot be used to calculate accuracy metrics.

### Split the labeled samples

Create train, validation, and test CSV manifests from the paired, labeled `val_selection_cropped` subset:

```powershell
python scripts/split_kitti_selection_P3.py `
  --root "C:\path\to\data_depth_selection\depth_selection\val_selection_cropped" `
  --output "data\kitti_selection_split" `
  --seed 42
```

Use the exact path on your computer. The split script should report the number of paired samples in each split. If your script uses different options, check:

```powershell
python scripts/split_kitti_selection_P3.py --help
```

This is an experimental split of the selected labeled subset, not KITTI’s official training/testing split. Keep all frames from a source drive together in the same split to reduce train/test leakage.

### Train the CNN

The depth CNN receives an RGB image and predicts a per-pixel depth map. It is trained with ground-truth depth; invalid depth pixels are ignored. The checkpoint with the best validation result is saved for inference.

```powershell
python scripts/train_depth_CNN_P3.py `
  --split-dir "data\kitti_selection_split" `
  --epochs 20 `
  --batch-size 2 `
  --depth-scale 256 `
  --max-depth 80
```

If memory is limited, reduce the batch size:

```powershell
python scripts/train_depth_CNN_P3.py `
  --split-dir "data\kitti_selection_split" `
  --epochs 20 `
  --batch-size 1 `
  --depth-scale 256 `
  --max-depth 80
```

Expected outputs include a trained checkpoint and training/validation metrics under `runs/`. Check the script's help if any option differs:

```powershell
python scripts/train_depth_CNN_P3.py --help
```

### Test on held-out KITTI samples

Evaluate on the generated test manifest. Use the checkpoint produced by training:

```powershell
python scripts/test_depth_CNN_P3.py `
  --test-csv "data\kitti_selection_split\test.csv" `
  --checkpoint "runs\kitti_depth_cnn\depth_cnn_best.pt" `
  --output "runs\depth_test"
```

The tester should report depth metrics such as MAE, RMSE, AbsRel, and Delta1 over valid pixels, and save an inspection preview. Confirm the actual checkpoint/output paths printed by the training run.

### Test on your own image or video

For a single image:

```powershell
python scripts/test_depth_CNN_P3.py `
  --input "C:\path\to\traffic.jpg" `
  --checkpoint "runs\kitti_depth_cnn\depth_cnn_best.pt" `
  --output "runs\depth_test"
```

For a video:

```powershell
python scripts/test_depth_CNN_P3.py `
  --input "C:\path\to\traffic.mp4" `
  --checkpoint "runs\kitti_depth_cnn\depth_cnn_best.pt" `
  --max-frames 300 `
  --output "runs\depth_test"
```

Use `--max-frames 0` to process the entire video if supported by the script. Visual inspection on your own footage does not provide accuracy metrics unless matching ground-truth depth is available.

### Combine object detections with depth

Object detection and depth estimation produce different outputs:

- **Detector:** object classes, confidence scores, and bounding boxes.
- **Depth CNN:** a per-pixel depth map.
- **Combined estimate:** a representative depth sampled from the central region of each detected object’s box.

The result is an approximate camera-forward depth for each detected object. This is not yet a time-to-collision calculation; it does not track objects or estimate their relative velocity. Occlusion, box overlap, domain differences, and CNN error can all affect these estimates.

For combined video detection and depth, see the project’s video integration script and its available options:

```powershell
python scripts/depth_estimationVid_P3.py --help
```

## Results and media

Add reviewed example media under `docs/media/`. Prefer small compressed files, and avoid committing full-resolution datasets or long videos.

Suggested layout:

```text
docs/
└── media/
    ├── detection_depth_example.jpg
    └── detection_depth_demo.mp4
```

Embed a still image in the README:

```markdown
![Object detections and estimated depth](runs/depth_video/test_video1_inspection.jpg)
```

Link a demo video:

```markdown
[Watch the object detection and depth-estimation demo](runs/depth_video/test_video1_depth_annotated.mp4)
```

Replace these example filenames with your actual inspection outputs. If the generated result is under `runs/`, copy the selected image/video into `docs/media/` before embedding it. Do not commit the entire `runs/` directory.

## Environment setup

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the project dependencies:

```powershell
pip install -r requirements.txt
```

For NVIDIA GPU acceleration, install the PyTorch build compatible with your CUDA setup using the instructions at [pytorch.org](https://pytorch.org/get-started/locally/). CPU inference/training may be significantly slower.

## Important limitations

- The KITTI selected labeled subset is small and was not designed as a large from-scratch training set.
- A model trained from scratch on a small sample can perform poorly; report the split and limitations with results.
- KITTI is a particular driving domain. Results may not transfer to BDD100K or locally recorded video.
- Monocular predicted depth is approximate. It is not a substitute for calibrated ranging or a safety-rated sensor.
- Validate predictions against labeled, representative real-world data before interpreting distances.
- KITTI dataset use is subject to its terms and citation requirements; review the official [KITTI depth benchmark page](https://www.cvlibs.net/datasets/kitti/eval_depth.php).

## Future work

Document these phases after implementing and testing them:

- **Phase 4:** object tracking and time-to-collision estimation.
- **Phase 5:** decision logic and warning thresholds.
- **Phase 6:** overlay warnings/signals on output video.
- **Phase 7:** independent LiDAR-based distance estimation and sensor fusion.