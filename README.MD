# Cat Detector / Christmas Tree Defender 🎄🐈

This project uses computer vision to detect cats (and other small pets) getting too close to a specific area, like a Christmas tree, and plays a deterrent sound to scare them away.

## How it Works

The project uses a webcam feed and the **MobileNetSSD** pre-trained object detection model to identify animals. It defines specific "zones":
- **Tree Zone**: The restricted area.
- **Scan Zone** (Motion Detection version): A larger area around the tree to look for movement before running the heavier AI model.

When a cat intersects with the Tree Zone beyond a certain threshold, the system triggers an audio alert (like a bell, hiss, or vacuum sound) using Pygame.

## Files
- `cat-detector.py`: The standard detection script running the AI model on every frame.
- `cat-detector-motion-detect.py`: An optimized script that uses frame differencing (motion detection) to trigger the AI model only when movement is detected, saving processing power.

## Requirements

Ensure you have the required Python packages installed. You can install them via pip:
```bash
pip install opencv-python numpy pygame
```
*Note: The project comes with a pre-trained Caffe model (`MobileNetSSD_deploy.caffemodel` / `.prototxt.txt`).*

## Setup and Usage

1. **Activate the Virtual Environment**:
   ```bash
   source .venv/bin/activate
   ```

2. **Run the standard detector**:
   ```bash
   python cat-detector.py
   ```

3. **Run the optimized motion detector**:
   ```bash
   python cat-detector-motion-detect.py
   ```

Press `q` with the video window focused to quit the stream and exit the program.

## Configuration
- **Audio Files**: You can change the deterrent sound by editing the `AUDIO_FILE` or `AUDIO_FILES` variables in the scripts to use one of the included audio files (`bell.wav`, `hiss.wav`, `bang.wav`, `vacuum.wav`). 
- **Zones**: You might need to tune the coordinates of the `tree_box` or `TREE_ZONE` in the scripts to match the location of your tree in your specific camera feed.