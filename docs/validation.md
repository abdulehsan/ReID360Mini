# Validation

InsightFace 2.1, buffalo_l, and ONNX Runtime 1.32 ran on Windows with the CPU execution provider. The first simulated approach was unknown. The test enrolled five distinct translations of the public astronaut sample bundled with scikit-image, then recognized the enrolled identity on later approaches. These image variations exercise the software path. They do not measure performance across people or real capture conditions.

| Check | Result |
| --- | --- |
| Simulated distance to Python decision | 20 checks, 141 ms median, 172 ms maximum |
| Simulated serial distance to output command, including SQLite | 20 checks, 162.6 ms median, 182.2 ms maximum |
| Unit and integration tests | Five passed, including enrollment, duplicate refusal, the five-second timeout, fault handling, serial loopback, and the API |
| Windows API executable | `/recognize`, `/decide`, and the client worked with real buffalo_l inference over localhost |
| Uno sketch | Compiled with AVR 1.8.8 and LiquidCrystal I2C 1.1.2 |

Python decision timing ends when the result state is set, before the SQLite write. The serial loopback timing starts with a simulated distance message and ends when the green LED and double-beep command is available to read. The loopback also rejected a different public sample at a cosine score of −0.001. These checks omit the physical sensor, webcam startup, and delivery to the Uno. Hardware sensor-to-indicator timing, physical webcam behavior, and Arduino upload and wiring remain untested.

## CUDA dashboard update

Both buffalo_l models were warmed at launch. Then each backend ran 20 simulated approaches with the same scikit-image astronaut photo and a temporary database. Timing starts at the simulated proximity transition and ends when Python sets the face decision.

| Backend | First approach | Median | Maximum |
| --- | ---: | ---: | ---: |
| CPU, ONNX Runtime 1.32 | 152.7 ms | 148.4 ms | 185.3 ms |
| RTX 3050 Ti Laptop GPU, ONNX Runtime GPU 1.22 | 27.7 ms | 22.0 ms | 27.7 ms |

A separate profiling run recorded CUDA kernels for both the detector and the recognizer. A Gradio client test on the GPU dashboard returned an unknown face with the red indicator, then returned to idle when the simulated person left. Browser checks covered the desktop layout, a 430 px viewport, the History tab, and the shortcut from an unknown face to Enrollment. The benchmark omits webcam startup, browser display delay, and the physical Arduino.
