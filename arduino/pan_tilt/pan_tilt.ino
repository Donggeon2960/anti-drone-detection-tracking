#include <Servo.h>
#include <LiquidCrystal.h>

// 핀 배치 (day6_fusion.py 기준)
const int PAN_PIN  = 9;
const int TILT_PIN = 10;
const int LED_PIN  = 13;

// LiquidCrystal(RS=7, E=8, D4=4, D5=5, D6=6, D7=3)
LiquidCrystal lcd(7, 8, 4, 5, 6, 3);

Servo panServo;
Servo tiltServo;

String incoming = "";
unsigned long lastReceived = 0;
const unsigned long TIMEOUT_MS = 3000;  // 3초 무신호 → 모니터링 복귀
bool isDroneDetected = false;

void showMonitoring() {
    digitalWrite(LED_PIN, LOW);
    lcd.clear();
    lcd.print("Anti-Drone");
    lcd.setCursor(0, 1);
    lcd.print("Monitoring...");
    isDroneDetected = false;
}

void showDetected(int pan, int tilt) {
    digitalWrite(LED_PIN, HIGH);
    lcd.clear();
    lcd.print("DRONE DETECTED!");
    lcd.setCursor(0, 1);
    lcd.print("P:");
    lcd.print(pan);
    lcd.print(" T:");
    lcd.print(tilt);
    isDroneDetected = true;
}

void setup() {
    Serial.begin(9600);
    panServo.attach(PAN_PIN);
    tiltServo.attach(TILT_PIN);
    panServo.write(90);
    tiltServo.write(90);
    pinMode(LED_PIN, OUTPUT);
    digitalWrite(LED_PIN, LOW);
    lcd.begin(16, 2);
    showMonitoring();
    incoming.reserve(20);
}

void loop() {
    // 타임아웃: 3초 이상 신호 없으면 초기화
    if (isDroneDetected && (millis() - lastReceived > TIMEOUT_MS)) {
        panServo.write(90);
        tiltServo.write(90);
        showMonitoring();
    }

    while (Serial.available()) {
        char c = (char)Serial.read();
        if (c == '\n') {
            int comma = incoming.indexOf(',');
            if (comma > 0) {
                int pan  = constrain(incoming.substring(0, comma).toInt(), 0, 180);
                int tilt = constrain(incoming.substring(comma + 1).toInt(), 0, 180);
                panServo.write(pan);
                tiltServo.write(tilt);
                lastReceived = millis();

                // 90,90 = 종료/리셋 신호
                if (pan == 90 && tilt == 90) {
                    showMonitoring();
                } else {
                    showDetected(pan, tilt);
                }
            }
            incoming = "";
        } else {
            incoming += c;
        }
    }
}
