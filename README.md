# Face Door · AI 316

A proximity-triggered, local face-recognition prototype for an Arduino Uno. The Uno reports distance. Python opens the webcam when someone comes closer than 60 cm, checks for one face, and returns the LCD, LED, and buzzer outputs. The camera is released when the person steps at least 65 cm away. A five-second check with no usable face displays **NO FACE FOUND**.

## Run the dashboard on Windows

Run the commands from the project root. On this laptop, the Python 3.11 environment is already in `.venv`. From a fresh checkout, install uv and run `uv sync --locked` with Python 3.11. Model files are separate from the source.

```powershell
$env:FACE_DOOR_ADMIN_PIN = Read-Host 'Set a local admin PIN' -MaskInput
.\.venv\Scripts\python.exe -m face_door dashboard
```

Open [the dashboard](http://127.0.0.1:7860/). In simulation, use **Simulate approach** and **Simulate leaving**. To supply a local photo, expand **Use a test image** on the Monitor tab. Leave it empty to use the webcam. For the hardware setup, add `--com-port auto` (or an explicit port like `--com-port COM3`). Use `--webcam 1` to select a different webcam. Press **Ctrl+C** in the launch terminal to close the server.

On the first run, your face should show **UNKNOWN PERSON**. Click **Enroll this person**, enter the admin PIN and a name, and start enrollment. Capture 5–10 distinct, sharp frames with one face, moving slightly between captures. For a photo-based simulation, use **Optional enrollment sample** and replace it before each capture. For the live webcam, leave that upload empty. The system rejects duplicate faces and assigns an ID automatically. Step away and approach again to verify the match. Deleting a person requires the PIN and explicit confirmation.

The default cosine threshold is **0.50**. Set a different threshold with `--threshold`. The events table and charts use `data/face-door.sqlite3`. That database holds names, embedding templates, and event records. Local image uploads may be cached temporarily under `.tools/gradio-cache`. The repository ignores images, embeddings, databases, and models.

## Models

Use the official buffalo_l archive and put only `det_10g.onnx` and `w600k_r50.onnx` in `models/buffalo_l`. InsightFace runs those detection and recognition models through ONNX Runtime. The model weights are licensed separately from the Python library for non-commercial research. [Official weights](https://github.com/deepinsight/insightface/releases/tag/v0.7) · [Model license information](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md)

On Windows with a compatible NVIDIA driver, run `.\scripts\setup-gpu.ps1` once after `uv sync`. The CUDA runtime libraries install in the ignored `.tools/gpu` folder. Source runs auto-select CUDA when both models initialize successfully and use CPU otherwise. The dashboard shows which provider is active. Use `--device cuda` to require GPU operation or `--device cpu` for a CPU-only run. The packaged API defaults to CPU. [ONNX Runtime CUDA requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)

## Run the API and client

```powershell
.\.venv\Scripts\python.exe -m face_door api
```

In another terminal, call the API with an image or a distance. `/recognize` accepts a multipart field named `image`. `/decide` accepts a form field named `distance` in centimeters and an optional multipart `image`. The API returns a decision and records image checks in SQLite. Physical outputs are controlled by the dashboard's Arduino session. [Interactive API documentation](http://127.0.0.1:8000/docs)

```powershell
.\.venv\Scripts\python.exe scripts/client.py recognize path\to\photo.jpg
.\.venv\Scripts\python.exe scripts/client.py decide 32 --image path\to\photo.jpg
```

Build the Windows API server with `.\scripts\build.ps1`, then run `.\dist\FaceDoorAPI\FaceDoorAPI.exe` from the project root. Keep the executable with its `_internal` directory and supply the external weights separately. Use `--models` and `--database` for alternate paths.

See [the Arduino guide](docs/hardware.md) for wiring and upload steps and [the validation report](docs/validation.md) for measured latency. This classroom prototype uses appearance matching and indicator outputs. It has no liveness check and does not drive a lock.
