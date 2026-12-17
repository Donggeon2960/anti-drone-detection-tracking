# Tinkercad 가상 Arduino — Pan/Tilt 서보 짐벌 설계 가이드

> **목적**: Python(PC) ↔ Arduino 시리얼 통신으로 드론 좌표(`PAN,TILT\n`)를 수신하고,  
> 2축 서보 짐벌이 드론 방향을 추적한다. LCD에 상태 표시, LED로 경고 점등.

---

## 1. Tinkercad 프로젝트 생성

1. [tinkercad.com](https://www.tinkercad.com) → **로그인** → **Circuits** → **새 회로 만들기**
2. 제목을 `Anti-Drone Pan-Tilt Gimbal`으로 설정
3. **편집기** 화면이 열리면 우측 **부품 패널**에서 검색하여 배치 시작

---

## 2. 필요 부품 목록

| 부품 | 수량 | Tinkercad 검색어 |
|------|------|-----------------|
| Arduino Uno R3 | 1 | `Arduino Uno` |
| 서보 모터 (SG90 계열) | 2 | `Servo Motor` |
| LCD 16×2 (병렬) | 1 | `LCD 16 x 2` |
| 포텐셔미터 10kΩ | 1 | `Potentiometer` — LCD 대비 조절용 |
| LED (빨간색) | 1 | `LED (Red)` |
| 저항 220Ω | 1 | `Resistor 220 ohm` |
| 브레드보드 (소형) | 1 | `Small Breadboard` |
| 점퍼선 | 여러 개 | `Wires` (자동 생성) |

---

## 3. 회로 배선 (핀 연결 표)

### 3-1. 서보 모터 배선

서보 모터는 핀 3개: **Signal(주황/노란색) / VCC(빨간색) / GND(갈색/검정)**

| 서보 | Signal 핀 | VCC | GND |
|------|-----------|-----|-----|
| Pan (좌우) | Arduino D9 | 5V | GND |
| Tilt (상하) | Arduino D10 | 5V | GND |

> ⚠️ 서보 2개를 Arduino 5V에 직접 연결하면 전류 부족 가능.  
> Tinkercad 시뮬레이션에서는 문제없지만, 실물 연결 시 외부 5V 전원 권장.

### 3-2. LCD 16×2 배선 (4비트 병렬 모드)

| LCD 핀 번호 | LCD 핀 이름 | 연결 대상 |
|-------------|-------------|-----------|
| 1 | VSS | GND |
| 2 | VDD | 5V |
| 3 | V0 (대비) | 포텐셔미터 중간 핀 |
| 4 | RS | Arduino D7 |
| 5 | RW | GND (읽기 안 씀) |
| 6 | E | Arduino D8 |
| 7~10 | D0~D3 | 연결 안 함 (4비트 모드) |
| 11 | D4 | Arduino D4 |
| 12 | D5 | Arduino D5 |
| 13 | D6 | Arduino D6 |
| 14 | D7 | Arduino D3 |
| 15 | A (백라이트+) | 5V |
| 16 | K (백라이트−) | GND |

**포텐셔미터 연결**:
- 왼쪽 핀 → GND
- 오른쪽 핀 → 5V
- 중간 핀 → LCD V0(3번)

### 3-3. LED 배선

| 연결 | 대상 |
|------|------|
| LED 양극(긴 다리 +) | 저항 220Ω → Arduino D13 |
| LED 음극(짧은 다리 −) | GND |

---

## 4. Tinkercad 배선 단계별 절차

1. **Arduino Uno** 를 편집기 중앙에 배치
2. **브레드보드**를 Arduino 옆에 배치 (전원 레일 활용)
3. 브레드보드 **+레일 → Arduino 5V** / **−레일 → Arduino GND** 연결
4. **Pan 서보** 배치 → Signal → D9, VCC → +레일, GND → −레일
5. **Tilt 서보** 배치 → Signal → D10, VCC → +레일, GND → −레일
6. **LCD 16×2** 배치 → 위 표대로 배선
7. **포텐셔미터** → 위 표대로 배선
8. **LED + 저항** → D13 → 저항 → LED 양극 → LED 음극 → GND

---

## 5. Arduino 펌웨어 코드

> Tinkercad의 **코드 편집기**(우측 상단 `코드` 버튼)에 아래를 붙여넣기.  
> 언어: **텍스트(C++ Arduino)**

```cpp
/*
 * Anti-Drone Pan/Tilt 짐벌 제어 펌웨어
 *
 * 수신 포맷: "PAN,TILT\n"  (예: "112,63\n")
 * Pan  범위: 0 ~ 180 (좌우)
 * Tilt 범위: 0 ~ 180 (상하)
 * Baud Rate: 9600
 *
 * 핀 배치:
 *   D9   → Pan 서보 Signal
 *   D10  → Tilt 서보 Signal
 *   D13  → 경고 LED
 *   D3,4,5,6,7,8 → LCD (D7,D4,D5,D6,RS,E)
 */

#include <Servo.h>
#include <LiquidCrystal.h>

// ── 핀 설정 ──────────────────────────────────────────────────
#define PIN_PAN_SERVO   9
#define PIN_TILT_SERVO  10
#define PIN_LED         13

// LCD(RS, E, D4, D5, D6, D7)
LiquidCrystal lcd(7, 8, 4, 5, 6, 3);

Servo panServo;
Servo tiltServo;

// ── 상태 변수 ─────────────────────────────────────────────────
int currentPan  = 90;   // 초기 중앙 위치
int currentTilt = 90;

bool droneDetected  = false;
unsigned long lastReceiveMs = 0;
const unsigned long TIMEOUT_MS = 3000;   // 3초 수신 없으면 대기 상태


// ── 초기화 ───────────────────────────────────────────────────
void setup() {
  Serial.begin(9600);

  panServo.attach(PIN_PAN_SERVO);
  tiltServo.attach(PIN_TILT_SERVO);
  panServo.write(currentPan);
  tiltServo.write(currentTilt);

  pinMode(PIN_LED, OUTPUT);
  digitalWrite(PIN_LED, LOW);

  lcd.begin(16, 2);
  lcd.clear();
  lcd.setCursor(0, 0);
  lcd.print("Anti-Drone PoC");
  lcd.setCursor(0, 1);
  lcd.print("Waiting...");

  delay(1000);
}


// ── 메인 루프 ─────────────────────────────────────────────────
void loop() {
  // 시리얼 수신 처리
  if (Serial.available() > 0) {
    String line = Serial.readStringUntil('\n');
    line.trim();

    // "PAN,TILT" 파싱
    int commaIdx = line.indexOf(',');
    if (commaIdx > 0) {
      int pan  = line.substring(0, commaIdx).toInt();
      int tilt = line.substring(commaIdx + 1).toInt();

      // 범위 제한 (안전)
      pan  = constrain(pan,  0, 180);
      tilt = constrain(tilt, 0, 180);

      currentPan  = pan;
      currentTilt = tilt;

      panServo.write(pan);
      tiltServo.write(tilt);

      droneDetected  = true;
      lastReceiveMs  = millis();

      // LED 경고 점등
      digitalWrite(PIN_LED, HIGH);

      // LCD 업데이트
      lcd.clear();
      lcd.setCursor(0, 0);
      lcd.print("DRONE DETECTED!");
      lcd.setCursor(0, 1);
      lcd.print("P:");
      lcd.print(pan);
      lcd.print(" T:");
      lcd.print(tilt);
      lcd.print("   ");
    }
  }

  // 타임아웃: 일정 시간 수신 없으면 대기 상태로 전환
  if (droneDetected && (millis() - lastReceiveMs > TIMEOUT_MS)) {
    droneDetected = false;
    digitalWrite(PIN_LED, LOW);

    lcd.clear();
    lcd.setCursor(0, 0);
    lcd.print("Tracking...OFF");
    lcd.setCursor(0, 1);
    lcd.print("P:90 T:90      ");

    // 서보를 중앙으로 복귀
    panServo.write(90);
    tiltServo.write(90);
    currentPan  = 90;
    currentTilt = 90;
  }
}
```

---

## 6. Tinkercad 시뮬레이션 실행 방법

### 6-1. 시리얼 모니터 테스트

1. 우측 상단 **시뮬레이션 시작(▶)** 클릭
2. 하단의 **시리얼 모니터** 열기 (아이콘 또는 `직렬 모니터`)
3. Baud rate를 **9600**으로 설정
4. 입력창에 `112,63` 입력 후 **전송**
5. 서보 각도 변경 + LCD 업데이트 + LED 점등 확인

### 6-2. 테스트 입력 예시

| 입력 | 의미 |
|------|------|
| `90,90` | 중앙 정렬 |
| `0,90` | 최대 왼쪽 |
| `180,90` | 최대 오른쪽 |
| `90,0` | 최대 위 |
| `90,180` | 최대 아래 |
| `45,135` | 좌하단 방향 |

### 6-3. 타임아웃 확인

- 데이터 전송 후 3초 대기
- 서보가 자동으로 `90,90` 복귀하고 LED 꺼짐 확인

---

## 7. Python ↔ Arduino 시리얼 통신 연동 (Day 10~11)

Tinkercad 시뮬레이션 완료 후, 실물 Arduino 연결 시 사용하는 Python 코드 예시:

```python
# src/serial_test.py — 시리얼 통신 테스트 (Day 10 예비)
import serial
import time

PORT  = "COM3"   # Windows: 장치관리자에서 확인. Linux: /dev/ttyUSB0 등
BAUD  = 9600

def send_servo(ser: serial.Serial, pan: int, tilt: int) -> None:
    """Arduino에 서보 좌표 전송"""
    pan  = max(0, min(180, pan))
    tilt = max(0, min(180, tilt))
    cmd  = f"{pan},{tilt}\n"
    ser.write(cmd.encode("utf-8"))

# 테스트 실행
with serial.Serial(PORT, BAUD, timeout=1) as ser:
    time.sleep(2)   # Arduino 리셋 대기
    print("연결 성공!")

    for pan in range(0, 181, 30):
        print(f"Pan={pan}, Tilt=90 전송")
        send_servo(ser, pan, 90)
        time.sleep(0.5)

    send_servo(ser, 90, 90)   # 중앙 복귀
    print("완료 — 중앙 복귀")
```

---

## 8. 좌표 변환 공식 (Day 7 구현 내용)

Python에서 OpenCV bbox 중심좌표 → 서보 각도 변환:

```python
def bbox_center_to_servo(cx: float, cy: float,
                          frame_w: int, frame_h: int) -> tuple[int, int]:
    """
    cx, cy : bbox 중심 픽셀 좌표
    frame_w, frame_h : 영상 해상도 (예: 640, 480)
    반환: (pan_angle, tilt_angle) — 0~180
    """
    pan  = int((cx / frame_w) * 180)
    tilt = int((cy / frame_h) * 180)
    pan  = max(0, min(180, pan))
    tilt = max(0, min(180, tilt))
    return pan, tilt
```

---

## 9. Tinkercad 작업 저장 & 공유

1. **자동 저장**: Tinkercad는 실시간 자동 저장 (브라우저 닫아도 유지)
2. **공유 링크**: 우측 상단 `내보내기` 또는 `공유` → 링크 복사
3. **시연 백업**: 시뮬레이션 영상을 `OBS Studio`로 녹화 후 발표 자료에 삽입 권장

---

## 10. 체크리스트

- [ ] Tinkercad 회로 배선 완료 (서보 2개 + LCD + LED)
- [ ] 펌웨어 업로드 후 시뮬레이션 실행
- [ ] 시리얼 모니터에서 `112,63` 전송 → 서보 이동 + LCD 확인
- [ ] 타임아웃 3초 후 중앙 복귀 + LED 꺼짐 확인
- [ ] 실물 Arduino 연결 후 `src/serial_test.py`로 통신 검증 (Day 10)
- [ ] Day 7 좌표 변환 코드와 통합 (Day 11)

---

## 핀 배치 요약 (빠른 참조)

```
Arduino Uno
  D3  → LCD D7       D9  → Pan 서보
  D4  → LCD D4       D10 → Tilt 서보
  D5  → LCD D5       D13 → 경고 LED
  D6  → LCD D6
  D7  → LCD RS
  D8  → LCD E
  5V  → 서보 VCC / LCD VDD / LCD 백라이트 A / 포텐셔미터
  GND → 서보 GND / LCD VSS/RW/K / 포텐셔미터 / LED 음극
```
