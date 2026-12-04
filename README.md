# ⚡ ASTRA — Cinematic AR Engine

### Bringing Mythological Visual Effects to Life Through Computer Vision

ASTRA is a Mahabharata-inspired, real-time augmented reality visual effects engine that transforms ordinary webcam footage into an interactive cinematic experience using artificial intelligence, computer vision and procedural graphics.

The project combines pretrained hand-tracking models, gesture recognition, mathematical animations and dynamic environmental effects to create an immersive digital experience without requiring physical controllers.

## ✨ Features

- Real-time hand tracking and gesture recognition.
- Forehead-touch-based celestial summoning.
- Mahabharata-inspired golden celestial artwork.
- Dynamic golden aura around the head.
- Animated thunderstorm environment.
- Procedurally generated storm clouds.
- Real-time rainfall and branching lightning.
- Smooth celestial animations.
- Golden particle effects and cinematic glow.
- Full-screen celestial energy finale.
- Automatic reset on tracking loss.
- Keyboard-based preview and debugging mode.

## 🛠️ Tech Stack

| Technology | Application |
|---|---|
| Python | Core programming language |
| OpenCV | Webcam processing and visual rendering |
| MediaPipe | Pretrained hand landmark detection |
| NumPy | Mathematical calculations and image processing |
| Bézier Curves | Procedural curved artwork |
| Gaussian Blur | Cinematic glow and bloom effects |
| State Machines | Animation and gesture management |

## 🧠 System Architecture

```text
Live Webcam Feed
       │
       ▼
OpenCV Frame Processing
       │
       ▼
MediaPipe Hand Tracking
       │
       ▼
Gesture Recognition
       │
       ▼
Animation State Machine
       │
       ├── Celestial Artwork
       ├── Divine Aura
       ├── Weather Simulation
       ├── Particle Animation
       └── Cinematic Energy Effects
       │
       ▼
Real-Time AR Rendering
       │
       ▼
Interactive Webcam Output
```

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/wadhwahemant/ASTRA-Cinematic-AR.git
cd ASTRA-Cinematic-AR
```

### 2. Install dependencies

```bash
pip install opencv-python mediapipe numpy
```

### 3. Download the pretrained model

Download the MediaPipe `hand_landmarker.task` model from the official MediaPipe Hand Landmarker documentation and place it in the project directory.

### 4. Run the application

```bash
python astra.py
```

## 🎮 Keyboard Controls

| Key | Function |
|---|---|
| Space | Preview cinematic animation stages |
| D | Toggle hand-tracking debugging |
| R | Reset the environment |
| Q | Exit the application |

## 📂 Project Structure

```text
ASTRA-Cinematic-AR/
├── astra.py
├── hand_landmarker.task
├── requirements.txt
├── .gitignore
└── README.md
```

## 🔬 Technical Concepts

ASTRA explores several fundamental concepts in artificial intelligence and computer graphics:

- Computer vision
- Hand landmark detection
- Gesture-based human-computer interaction
- Procedural graphics generation
- Bézier curve modelling
- Particle systems
- Alpha compositing
- Image segmentation approximations
- Animation state machines
- Real-time environmental simulation
- Augmented reality

## 🎯 Project Objective

The primary objective of ASTRA is to explore how pretrained AI models can be combined with traditional programming, mathematics and computer graphics to create immersive interactive applications.

Rather than relying entirely on AI-generated visuals, ASTRA uses computer vision for tracking and procedural algorithms for real-time visual effects.

## 🚀 Future Development

- [ ] Photorealistic 3D assets
- [ ] GPU-accelerated rendering
- [ ] ModernGL integration
- [ ] GLSL shaders
- [ ] Volumetric storm clouds
- [ ] Advanced foreground segmentation
- [ ] Spatial audio effects
- [ ] Multiple celestial themes
- [ ] Gesture-controlled portals
- [ ] Improved tracking stability
- [ ] Downloadable Windows desktop application

## ⚠️ Disclaimer

ASTRA is an experimental educational and entertainment project. All celestial, weather and energy effects are digitally simulated.

The project is inspired by Indian mythology and is intended to explore its artistic representation through modern technology.

## 👨‍💻 Developer

**Hemant Wadhwa**

Computer Science and Engineering | Artificial Intelligence | Full Stack Development

## ⭐ Support

If you find this project interesting, consider starring the repository and contributing suggestions for future improvements.

---

**ASTRA — Where Ancient Mythology Meets Modern Technology.**