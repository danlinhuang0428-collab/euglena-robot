# Euglena Robot · 眼虫机器人 — Project Files

A phototaxis "Euglena" robot: open your palm to the camera (read as blue light) and the robot moves toward it; make a fist (red light) and it backs away. A web page reads the hand gesture and drives the robot.

This submission contains **only the final files**: the final **3D-print files** and the final **code**.

---

## Folder structure

```
euglena-robot/
├── README.md
│
├── 3D_print_files/                  ← final 3D-print files (STL / 3MF / OBJ)
│   ├── chassis/                     omni-wheel base
│   │   ├── base_plate_v2.stl        ×1  bottom plate
│   │   ├── motor_mount.stl          ×3  holds one STS3215 servo each
│   │   ├── leg.stl                  ×2  posts between base plate and top deck
│   │   └── hub58.stl                ×3  servo horn → 58 mm omni wheel
│   ├── body/                        shell, wave ring and microscope parts
│   │   ├── top_deck_v4.stl          ×1  top deck with 8 claws that carry the wave ring
│   │   ├── wave_ring_v4b.stl / .3mf ×1  rotating wave ring with internal gear (m1.5 × 90)
│   │   ├── pinion_v4.stl            ×1  24-tooth pinion, double-D bore for the motor shaft
│   │   ├── motor_tower_v4.stl       ×1  holds the NFP-JS30 gear motor
│   │   ├── cockpit_lower_crown_v4.stl ×1  lower cockpit, with 4 camera locating posts
│   │   ├── cockpit_upper_v4.stl     ×1  upper cockpit shell
│   │   ├── lamp_holder.stl          ×1  LED holder under the microscope stage
│   │   ├── stage_clip_x2.stl / .3mf ×2  clips that hold the microscope slide
│   │   └── microscope_platform_and_lamp_holder.obj   white print plate: camera platform, lens spacer, lamp holder + stage
│   ├── arms/                        green swinging arms
│   │   ├── arms_x3.obj              ×3  arm models
│   │   └── arms_print_plate.3mf         ready-to-print plate
│   └── tpu_skirt/                   soft skirt, silk TPU printed directly onto fabric
│       └── Ring_A_dots_mid.stl / .3mf
│
└── code/                            ← final code
    ├── firmware/lekiwi_mini/
    │   └── lekiwi_mini.ino          Arduino firmware (UNO R4 Minima)
    ├── web/                         gesture-controlled web page
    │   ├── index.html, app.js           on-screen Euglena
    │   ├── robot.html, robot-view.js    physical robot mode (robot's front camera)
    │   ├── robot.js                     Web Serial link to the Arduino
    │   ├── cams.js, style.css, robot-fist.html
    │   └── serve.py                     local web server
    ├── cad_scripts/                 Python scripts that generate the body parts above
    │   ├── cad/euglena_v4.py            main script (final version)
    │   ├── cad/euglena_v2.py, euglena_v3.py, lekiwi_cad.py   modules it imports
    │   ├── cad/data/*.json              shapes traced from my Blender model
    │   └── blender/                     reference meshes the script reads
    └── tpu_skirt_scripts/           Python scripts that generate the TPU skirt texture
        ├── generate_ring_A_mid.py       main script (final version)
        └── generate_ring_texture.py, generate_ring_A_v2.py   modules it imports
```

A `.3mf` next to an `.stl` of the same name is the same part saved as a ready-to-print plate (Bambu Studio).

---

## How to view the files

### 3D-print files
- **On GitHub:** click any `.stl` file — GitHub shows an interactive 3D viewer (drag to rotate, scroll to zoom).
- **On a computer:** open `.stl`, `.3mf` or `.obj` in a slicer (**Bambu Studio**, PrusaSlicer, Cura) or any 3D viewer (macOS Quick Look / Preview, Windows 3D Viewer, or Blender via *File → Import*).
- Units are millimetres.

### Code
- Every code file starts with a header comment that explains what it does and how to run it. All files can be read in any text editor or directly on GitHub.
- **Arduino firmware:** open `code/firmware/lekiwi_mini/lekiwi_mini.ino` in the **Arduino IDE** → board *Arduino UNO R4 Minima* → install the Feetech **SCServo** library → upload. The top of the file lists the wiring and every serial command.
- **Web page:** run `python3 code/web/serve.py`, then open in **Google Chrome**:
  - `http://localhost:5178/` — on-screen Euglena (uses the laptop webcam)
  - `http://localhost:5178/robot.html` — drive the robot (click "ROBOT" to connect over USB; Web Serial only works in Chrome on localhost)
- **CAD scripts:** `pip install numpy trimesh manifold3d==3.0.1 matplotlib`, then
  ```
  cd code/cad_scripts
  WAVE_STL=blender/parts_v2_wave_source.stl python cad/euglena_v4.py
  ```
  This writes `stl/v4/*.stl`, identical to the body parts in `3D_print_files/body/`.
- **TPU skirt script:** `pip install numpy trimesh`, then `python code/tpu_skirt_scripts/generate_ring_A_mid.py` → `Ring_A_dots_mid.stl / .3mf`.

---

## Credits and external resources

- **LeKiwi** open-source mobile robot (SIGRobotics-UIUC) — starting point for the omni-wheel chassis layout and kinematics: https://github.com/SIGRobotics-UIUC/LeKiwi · https://wiki.seeedstudio.com/lerobot_lekiwi/ · LeRobot kinematics: https://github.com/huggingface/lerobot
- **OpenFlexure Microscope** (v7) — reference for the microscope camera platform and lens spacer: https://openflexure.org
- **Feetech SCServo Arduino library** and the STS servo protocol.
- **Google MediaPipe Tasks Vision – Gesture Recognizer** (loaded from the jsDelivr CDN) — hand-gesture detection in the web page.
- **JetBrains Mono** font (Google Fonts).
- Python libraries: numpy, trimesh, manifold3d. Modeling in **Blender**.
- **AI use:** I designed the robot's concept and shape in Blender (and the green arms myself) and made the design decisions. **Claude Code (Anthropic)** helped me write and debug the code in this repo — the Arduino firmware, the web page, the parametric CAD scripts and the TPU texture generator — and helped write this README. All parts were printed, wired, assembled and tested by me.
