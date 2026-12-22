# RunVision AI

A Streamlit computer vision prototype for running form analysis using YOLO11 Pose and OpenCV.

## Features
- Upload an MP4 and analyse the largest detected person per frame.
- Visualise body skeleton and estimate 2D knee and elbow angles.
- Plot joint angles over time and download CSV and annotated video.
- Calculate average speed from a known distance and clip duration.
- Optionally blur detected head regions. Review the entire output before sharing: detection can miss faces.

## Run locally
Install Python 3.10+ and FFmpeg, then:
```bash
pip install -r requirements.txt
streamlit run app.py
```
The first run downloads pretrained YOLO11n-Pose weights. Internet access is required.

## Google Colab
Open [RunVision_AI_Colab.ipynb](RunVision_AI_Colab.ipynb) in Colab and run the cells in order. A GPU is recommended. Port preview availability depends on Colab.

## Datasets and models
See [datasets](datasets/README.md). The pretrained model uses COCO pose keypoints; no custom model has been trained in this repository.

## Limitations
Angles are 2D estimates and depend on camera viewpoint. Speed requires a known distance; it is not inferred from pixels. The prototype does not measure fatigue or diagnose injuries. Head blurring is not guaranteed anonymization. Videos are processed without audio. Test with consented footage and inspect outputs.

## Planned improvements
Cadence and step counting, torso inclination, calibrated stride analysis, running-specific training, sportswear detection and verified catalogue matching.

## Stack
Python, Ultralytics YOLO Pose, OpenCV, Streamlit, NumPy, Pandas and Plotly.
