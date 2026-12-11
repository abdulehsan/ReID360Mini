# Validation

InsightFace 2.1, buffalo_l, and ONNX Runtime 1.32 ran on Windows with the CPU execution provider. The first simulated approach was unknown. The test enrolled five distinct translations of the public astronaut sample bundled with scikit-image, then recognized the enrolled identity on later approaches. These image variations exercise the software path. They do not measure performance across people or real capture conditions.

| Check | Result |
| --- | --- |
| Simulated distance to Python decision | 20 checks, 141 ms median, 172 ms maximum |
| Unit and integration tests | Five passed, including enrollment, duplicate refusal, the five-second timeout, fault handling, serial loopback, and the API |
| Windows API executable | `/recognize`, `/decide`, and the client worked with real buffalo_l inference over localhost |
| Uno sketch | Compiled with AVR 1.8.8 and LiquidCrystal I2C 1.1.2 |

Timing starts when Python sees a simulated reading below 60 cm and ends when it sets the result state, before the SQLite write. It omits physical sensing, webcam startup, and serial delivery to the Uno. Hardware sensor-to-indicator timing, physical webcam behavior, and Arduino upload and wiring remain untested.
