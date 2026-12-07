# ReID-Gate

ReID-Gate is an AI 316 prototype that uses a door sensor, person re-identification, and the order of camera sightings to decide whether an entry into Room 1 is authorized. [System flow](docs/flow.md)

## Run the demo

Use Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). Run these commands from the project root.

```powershell
uv run --locked --extra dashboard reid-gate --dashboard
```

Open the [dashboard](http://127.0.0.1:8000/dashboard/) and choose **Valid corridor entry** or one of the other scenarios. The dashboard displays simulated camera views, distance, ReID score, actuator command, recent events, and charts. The API docs are available at [localhost:8000/docs](http://127.0.0.1:8000/docs).

```powershell
uv run --locked reid-gate-demo --db data/standalone-demo.sqlite3
uv run --locked reid-gate-client simulate "Valid corridor entry"
uv run --locked --group test python -m unittest discover -s tests -v
```

uv creates the environment from `uv.lock`. Add the `dashboard`, `vision`, or `hardware` extra only when you need it. The `build` group adds PyInstaller on demand. The headless OpenCV wheel provides frame capture and processing for the browser-based interface.

## Project layout

| Path | Contents |
| --- | --- |
| `src/reid_gate/` | Decision rules, live monitor, vision, enrollment, REST API, dashboard, and demo |
| `firmware/reid_gate/` | Arduino Uno sketch |
| `tests/` | Decision, serial protocol, API, and storage checks |
| `scripts/` | Windows packaging and optional model export |
| `docs/` | System flow and decision table |
| `models/` | Local ONNX weights and optional enrollment gallery |
| `data/`, `clips/`, `enrollment/` | Local logs, recordings, and enrollment photos |

## Try vision and enrollment

The workspace uses a fixed-size YOLOv8n COCO ONNX detector and an OSNet x0.25 MSMT17 ONNX encoder. The models go in `models/yolov8n.onnx` and `models/osnet.onnx`. [YOLOv8n export](https://huggingface.co/unileon-robotics/YOLO8-ONNX/blob/main/yolov8n.onnx) · [OSNet export](https://huggingface.co/anriha/osnet_x0_25_msmt17/blob/main/osnet_x0_25_msmt17.onnx)

```powershell
uv run --locked --extra vision reid-gate --vision
uv run --locked reid-gate-client reid models/bus-smoke.jpg
```

`POST /reid` accepts an image and returns person boxes, detector confidence, and any enrollment match. Detection works before enrollment. To build the gallery, place consenting participants' photos under folders such as `enrollment/alice/`, with one visible person per image.

```powershell
uv run --locked --extra vision reid-gate-enroll enrollment
```

For a fresh export, use `scripts/export_models.py` in a separate uv environment with PyTorch, Ultralytics, Torchreid, and ONNX installed. Use the MSMT17 OSNet x0.25 checkpoint. [Torchreid model zoo](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO)

## Use the FYP models

The sibling FYP project has **YOLO26l** and **OSNet IBN x1.0** PyTorch checkpoints. Use its existing Python environment to export them once, then run the ONNX files with the same Gradio dashboard. Replace the FYP path if the projects are laid out differently.

```powershell
$fyp = (Resolve-Path '../../FYP').Path
& "$fyp/.venv/Scripts/python.exe" scripts/export_models.py "$fyp/weights/osnet_ibn_x1_0_msmt17.pth" --yolo "$fyp/weights/yolo26l.pt" --osnet-variant osnet_ibn_x1_0 --torchreid-models "$fyp/Repos/deep-person-reid/torchreid/models" --output models/fyp
uv run --locked --extra dashboard --extra vision reid-gate --dashboard --vision --detector models/fyp/yolo26l.onnx --encoder models/fyp/osnet.onnx --gallery models/fyp/gallery.npz
```

Use a separate gallery for the FYP encoder. To create it, run `uv run --locked --extra vision reid-gate-enroll enrollment --detector models/fyp/yolo26l.onnx --encoder models/fyp/osnet.onnx --output models/fyp/gallery.npz`. The default Mini models stay available for quick CPU demos.

## Connect the Arduino Uno and cameras

Open `firmware/reid_gate/reid_gate.ino` in Arduino IDE, select **Arduino Uno** and the board's port, then verify and upload. The sketch reports HC-SR04 distance readings and controls the LEDs and an active buzzer. Position the sensor so it has a stable unobstructed reading within its valid range.

| Part | Uno connection |
| --- | --- |
| HC-SR04 VCC and GND | 5V and GND |
| HC-SR04 TRIG and ECHO | D9 and D10 |
| Green and red LEDs | D5 and D6 through individual 220–330 Ω resistors, cathodes to ground |
| Active buzzer control | D7 and common ground. Use a driver if the buzzer exceeds the pin rating. |

```powershell
uv run --locked --extra dashboard --extra vision --extra hardware reid-gate --dashboard --serial-port COM3 --webcam 0 --corridor clips/corridor.mp4 --room2 clips/room2.mp4
```

Replace the port and file paths with the local values. Both clips share a replay clock. Missing or ended feeds trigger the safe state. The live thresholds are configurable with `--door-threshold`, `--match-threshold`, and `--corridor-window`.

## Package for Windows

```powershell
.\scripts\build.ps1
.\dist\ReID-Gate\ReID-Gate.exe --dashboard
```

Use `-ApiOnly` for the smaller server bundle. Keep the executable beside its `_internal` directory and keep model and gallery files separate. The physical demo still needs validation of the proposal's targets for actuation latency, API response, and decision accuracy.
