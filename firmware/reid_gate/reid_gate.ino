// ReID-Gate Arduino Uno firmware. Serial commands are active-high.
const byte TRIG = 9;
const byte ECHO = 10;
const byte GREEN = 5;
const byte RED = 6;
const byte BUZZER = 7;
const unsigned long SAMPLE_MS = 100;
const unsigned long WATCHDOG_MS = 3000;

char line[24];
byte lineLength = 0;
bool discardLine = false;
bool receivedCommand = false;
unsigned long lastCommand = 0;
unsigned long lastSample = 0;

void outputs(bool green, bool red, bool buzzer) {
  digitalWrite(GREEN, green);
  digitalWrite(RED, red);
  digitalWrite(BUZZER, buzzer);
}

bool bitChar(char value) {
  return value == '0' || value == '1';
}

void readCommands() {
  while (Serial.available()) {
    char incoming = Serial.read();
    if (incoming == '\r') continue;
    if (incoming == '\n') {
      if (!discardLine && lineLength == 9 && strncmp(line, "SET,", 4) == 0 &&
          bitChar(line[4]) && line[5] == ',' && bitChar(line[6]) &&
          line[7] == ',' && bitChar(line[8])) {
        outputs(line[4] == '1', line[6] == '1', line[8] == '1');
        lastCommand = millis();
        receivedCommand = true;
      }
      lineLength = 0;
      discardLine = false;
    } else if (!discardLine && lineLength < sizeof(line)) {
      line[lineLength++] = incoming;
    } else {
      discardLine = true;
    }
  }
}

void reportDistance() {
  digitalWrite(TRIG, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG, LOW);
  unsigned long duration = pulseIn(ECHO, HIGH, 25000UL);
  Serial.print(F("DIST,"));
  if (duration == 0) {
    Serial.println(F("nan"));
  } else {
    Serial.println(duration * 0.01715f, 1);
  }
}

void setup() {
  pinMode(TRIG, OUTPUT);
  pinMode(ECHO, INPUT);
  pinMode(GREEN, OUTPUT);
  pinMode(RED, OUTPUT);
  pinMode(BUZZER, OUTPUT);
  outputs(false, true, true);
  Serial.begin(115200);
}

void loop() {
  readCommands();
  unsigned long now = millis();
  if (!receivedCommand || now - lastCommand >= WATCHDOG_MS) {
    outputs(false, true, true);
  }
  if (now - lastSample >= SAMPLE_MS) {
    lastSample = now;
    reportDistance();
  }
}
