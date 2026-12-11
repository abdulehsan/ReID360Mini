# Arduino Uno wiring and upload

| Part | Arduino Uno connection |
| --- | --- |
| HC-SR04 TRIG / ECHO | D9 / D10 |
| HC-SR04 VCC / GND | 5V / GND |
| Buzzer signal | D8 |
| Green and red LED anodes | D6 and D7, each in series with a 220–330 Ω resistor |
| LED cathodes | GND |
| 16×2 I²C LCD SDA / SCL | A4 / A5 |
| LCD VCC / GND | 5V / GND |

Use a common ground. The sketch defaults to a passive piezo buzzer and LCD address `0x27`. Change `ACTIVE_BUZZER` for an active-high driven module and change `LCD_ADDRESS` to `0x3F` if required by the LCD backpack.

1. Open `firmware/face_door/face_door.ino` in Arduino IDE.
2. Install **LiquidCrystal I2C** by Frank de Brabander. The sketch was compiled with version 1.1.2 and the AVR 1.8.8 core. [Arduino library guide](https://docs.arduino.cc/libraries/liquidcrystal-i2c/)
3. Select **Arduino Uno** and the correct COM port, then verify and upload. Close Serial Monitor before starting Python.
4. Start the dashboard with `--com-port COM3`, replacing COM3 with the board's port. The LCD should show **SYSTEM READY** when distance readings arrive and the doorway is clear.

The Uno sends `D <cm>` or `D ERR` at 115200 baud. Python sends `S|<row 1>|<row 2>|<LED>|<beep>`. LEDs use `G`, `R`, or `-`. The buzzer uses `S` for short, `D` for two short beeps, `L` for long, and `N` for no new beep. If host messages stop for three seconds, the Uno displays **LINK LOST**, clears green, and shows red while powered.

Aim the sonar at a surface within its usable range when the doorway is clear. The host treats missing or out-of-range readings as a sensor fault. Step back to at least 65 cm to rearm. Physical upload, sensor placement, webcam startup time, and actual LED, LCD, and buzzer behavior require a bench test.

On the dashboard's **Monitor** tab, **Ultrasonic distance** shows the current distance and the last raw serial packet. A reading such as `D 47.1` confirms the Uno is reporting. `D ERR` means the Uno is responding but received no usable echo. Point the sensor at a flat wall about one meter away and check its wiring. If the panel shows **No distance packets** or a serial connection error, check the selected COM port and USB cable and close Arduino IDE's Serial Monitor. A **Simulation** label means the dashboard was started without `--com-port`.

In Arduino mode, leaving requires repeated readings of at least 65 cm over about half a second. A bad echo can interrupt the distance readout for up to 0.8 seconds without closing the camera. If the fault persists, the camera closes and a valid reading under 60 cm can start it again.
