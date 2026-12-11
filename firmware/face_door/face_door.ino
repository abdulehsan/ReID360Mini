#include <Wire.h>
#include <LiquidCrystal_I2C.h>
#include <string.h>

constexpr byte TRIG_PIN = 9;
constexpr byte ECHO_PIN = 10;
constexpr byte BUZZER_PIN = 8;
constexpr byte GREEN_PIN = 6;
constexpr byte RED_PIN = 7;
constexpr byte LCD_ADDRESS = 0x27;  // Change to 0x3F if required.
constexpr bool ACTIVE_BUZZER = false;
constexpr unsigned long SAMPLE_MS = 100;
constexpr unsigned long WATCHDOG_MS = 3000;
LiquidCrystal_I2C lcd(LCD_ADDRESS, 16, 2);

char screen[2][17] = {};
char line[42];
byte used = 0;
bool discardLine = false;
bool connected = false;
unsigned long lastHost = 0;
unsigned long lastSample = 0;
unsigned long phaseStart = 0;
char pattern = 'N';
byte phase = 0;

void showRow(byte row, const char* text) {
  char padded[17];
  memset(padded, ' ', 16);
  memcpy(padded, text, min(strlen(text), size_t(16)));
  padded[16] = '\0';
  if (strcmp(screen[row], padded) == 0) return;
  strcpy(screen[row], padded);
  lcd.setCursor(0, row);
  lcd.print(padded);
}

void sound(bool on) {
  if (ACTIVE_BUZZER) digitalWrite(BUZZER_PIN, on ? HIGH : LOW);
  else if (on) tone(BUZZER_PIN, 2000);
  else noTone(BUZZER_PIN);
}

void startSound(char requested) {
  pattern = requested;
  phase = 0;
  phaseStart = millis();
  sound(true);
}

void updateSound(unsigned long now) {
  if (pattern == 'N') return;
  const unsigned int span = pattern == 'L' ? 800 : (phase == 1 ? 100 : 150);
  if (now - phaseStart < span) return;
  if (pattern == 'D' && phase < 2) {
    ++phase;
    phaseStart = now;
    sound(phase == 2);
  } else {
    pattern = 'N';
    sound(false);
  }
}

void applyCommand() {
  if (strncmp(line, "S|", 2) != 0) return;
  char* first = line + 2;
  char* separator = strchr(first, '|');
  if (!separator) return;
  *separator = '\0';
  char* second = separator + 1;
  separator = strchr(second, '|');
  if (!separator) return;
  *separator = '\0';
  const char* flags = separator + 1;
  if (strlen(first) > 16 || strlen(second) > 16 || strlen(flags) != 3 || flags[1] != '|') return;
  const char led = flags[0], beep = flags[2];
  if (led != '-' && led != 'G' && led != 'R') return;
  if (beep != 'N' && beep != 'S' && beep != 'D' && beep != 'L') return;
  connected = true;
  lastHost = millis();
  showRow(0, first);
  showRow(1, second);
  digitalWrite(GREEN_PIN, led == 'G');
  digitalWrite(RED_PIN, led == 'R');
  if (beep != 'N') startSound(beep);
}

void readHost() {
  while (Serial.available() > 0) {
    const char ch = Serial.read();
    if (ch == '\r') continue;
    if (ch == '\n') {
      if (!discardLine) {
        line[used] = '\0';
        applyCommand();
      }
      used = 0;
      discardLine = false;
    } else if (!discardLine && used < sizeof(line) - 1) {
      line[used++] = ch;
    } else {
      discardLine = true;
    }
  }
}

void reportDistance() {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);
  const float cm = pulseIn(ECHO_PIN, HIGH, 24000UL) * 0.01715f;
  if (cm < 2 || cm > 400) Serial.println(F("D ERR"));
  else { Serial.print(F("D ")); Serial.println(cm, 1); }
}

void setup() {
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(GREEN_PIN, OUTPUT);
  pinMode(RED_PIN, OUTPUT);
  Serial.begin(115200);
  Wire.begin();
#if defined(WIRE_HAS_TIMEOUT)
  Wire.setWireTimeout(25000, true);
#endif
  lcd.init();
  lcd.backlight();
  showRow(0, "WAITING FOR HOST");
}

void loop() {
  readHost();
  const unsigned long now = millis();
  updateSound(now);
  if (connected && now - lastHost >= WATCHDOG_MS) {
    connected = false;
    pattern = 'N';
    sound(false);
    digitalWrite(GREEN_PIN, LOW);
    digitalWrite(RED_PIN, HIGH);
    showRow(0, "LINK LOST");
    showRow(1, "");
  }
  if (now - lastSample >= SAMPLE_MS) {
    lastSample = now;
    reportDistance();
  }
}
