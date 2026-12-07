# How ReID-Gate works

```mermaid
flowchart LR
    A["Corridor and Room 2 clips"] --> B["YOLOv8n detects people"]
    B --> C["OSNet describes each person"]
    C --> D["FAISS matches the enrollment gallery"]
    D --> E["Store the latest confident sighting"]
    F["Arduino reads the HC-SR04"] --> G["Python checks two near readings"]
    G --> H["Check people in the Room 1 webcam frame"]
    H --> I["Combine match, previous camera, and elapsed time"]
    E --> I
    I --> J["Send LED and buzzer command to Arduino"]
    I --> K["Record the event in SQLite"]
    K --> L["Dashboard and event API"]
```

1. **Build camera history.** Camera 1 covers the corridor, Camera 2 covers Room 1, and Camera 3 covers Room 2. Both rooms connect to the corridor. Background processing detects people in the two recorded streams, compares their appearance with the enrollment gallery, and keeps the latest confident sighting per participant.
2. **Detect a doorway event.** The Uno sends a `DIST,<centimeters>` line every 100 ms over serial at 115200 baud. Two consecutive readings below the default 50 cm threshold trigger one evaluation. The sensor rearms at 55 cm.
3. **Check the room and the path.** Python runs the same recognition pipeline on the Room 1 webcam frame. A matched participant needs a score above 0.70 and a prior corridor sighting within 20 seconds. It checks the previous sighting before storing the new Room 1 sighting.
4. **Act and log.** Python sends a `SET,<green>,<red>,<buzzer>` command. It records the selected decision, reason, distance, score, and previous camera in SQLite. The dashboard shows the latest command, recent decisions, and two summary charts.
5. **Handle failures.** A failed sensor, camera, or serial connection produces a safe-state event. While powered, the Uno independently switches to red and buzzer after three seconds without a valid command.

| Room 1 result | Decision | Outputs |
| --- | --- | --- |
| Confident enrolled match with a corridor sighting in time | Authorized | Green LED |
| Person detected without a confident enrolled match | Denied | Red LED and buzzer |
| Invalid or expired path, missing prior sighting, or multiple detected people | Alert | Red LED and buzzer |
| Door event with no person in the room frame | Sensor only | Buzzer |
| Camera, sensor, or serial fault | Safe state | Red LED and buzzer |

In simulation, scripted inputs exercise these decision rules and update the dashboard and log. The `/decide` API evaluates a supplied case independently. The live monitor alone sends commands to the Arduino.
