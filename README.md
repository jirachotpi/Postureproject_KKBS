# NangTrong (นั่งตรง) — AI Posture Monitor

ระบบตรวจจับท่านั่งแบบ Real-time จากกล้องด้านข้าง เพื่อป้องกันอาการ **Office Syndrome**
ใช้ **MediaPipe Pose** หาจุดข้อต่อ คำนวณ **Weighted Risk Score (0–100)** จาก 4 ตัวชี้วัด
แล้วแสดงผลผ่าน **Dashboard (Next.js)** พร้อมสถิติย้อนหลัง, Streaks และท่ายืดเหยียด

*Real-time side-view posture monitoring: MediaPipe pose estimation → personalised risk scoring → FastAPI → Next.js dashboard.*

![CI](https://github.com/jirachotpi/Postureproject_KKBS/actions/workflows/ci.yml/badge.svg)

---

## ✨ Features

| | |
| :--- | :--- |
| 🎥 **Live posture tracking** | วาดโครงร่างบนภาพกล้อง สีของกระดูกแต่ละส่วนเปลี่ยนตามสถานะของตัวชี้วัดนั้น |
| 📊 **Weighted Risk Score** | รวม 4 ตัวชี้วัด: คอยื่น (Forward Head) 30% · หลังค่อม (Slump) 35% · ยกแขน 20% · ไหล่เอียง 15% |
| 🎯 **Personal calibration** | นั่งปกติ 5 วินาที ระบบเรียนรู้ค่าเฉลี่ยและส่วนเบี่ยงเบนของแต่ละคน แล้วตั้งเกณฑ์ใหม่ (mean + k·σ) โดยไม่ต่ำกว่าเกณฑ์มาตรฐาน |
| ⏱️ **Time-buffered states** | GOOD → WARNING → BAD → CRITICAL ตามระยะเวลาที่นั่งผิดท่าต่อเนื่อง ไม่แจ้งเตือนจากการขยับชั่วคราว |
| 🧍 **Auto side & stand detection** | เลือกด้านซ้าย/ขวาที่กล้องเห็นชัดกว่าอัตโนมัติ หยุดนับเวลาเมื่อผู้ใช้ลุกขึ้นยืน และเตือนเมื่อกล้องไม่ได้มองจากด้านข้างตรงๆ |
| 📈 **Analytics & Streaks** | สถิติรายวัน/สัปดาห์/เดือน, Ergonomic score, ปฏิทิน Streak และ Achievement badges |
| 💾 **Works with or without MongoDB** | เก็บสถิติใน MongoDB ถ้าเชื่อมต่อได้ ถ้าไม่ได้จะบันทึกลง `backend/stats.json` แทน |
| 🌗 **Light / dark theme** | สลับธีมขาว/ดำได้จาก Navbar ระบบจำค่าที่เลือกไว้ สีสถานะผ่านเกณฑ์ความคมชัด WCAG AA ทั้งสองธีม |

## 🏗️ Architecture

```mermaid
flowchart LR
    CAM[Webcam / IP camera] --> CV[Camera thread<br/>OpenCV]
    CV --> ENG[posture_engine.py<br/>MediaPipe Pose<br/>Risk score + state machines]
    ENG --> API[FastAPI<br/>main.py]
    ENG --> DB[(MongoDB<br/>or stats.json)]
    ENG --> CFG[config.json<br/>thresholds + calibration]
    API -- MJPEG /video_feed --> WEB[Next.js dashboard]
    API -- JSON /status /history ... --> WEB
```

### Risk score
แต่ละตัวชี้วัดถูกแปลงเป็นคะแนน 0–100 แบบ piecewise linear:
`0 → warn` ได้ 0–50 และ `warn → critical` ได้ 50–100 แล้วถ่วงน้ำหนักรวมกัน
ถ้าคะแนนรวมเกิน 33 ต่อเนื่อง 15 / 30 / 60 วินาที สถานะจะเป็น WARNING / BAD / CRITICAL

| ตัวชี้วัด | วิธีคำนวณ |
| :--- | :--- |
| Forward Head (FHP) | ระยะแนวนอน หู–ไหล่ ÷ ความยาวลำตัวตอน Calibrate |
| Slump | มุมที่เส้น ไหล่–สะโพก เอนไปข้างหน้าจากแนวตั้ง (เอนพิงพนักไปข้างหลังนับเป็น 0) |
| Arm raise | มุม สะโพก–ไหล่–ศอก |
| Shoulder symmetry | ความต่างแนวตั้งของไหล่ซ้าย–ขวา ÷ ความยาวลำตัว |

## 🧰 Tech Stack

**Backend:** Python 3.11 · FastAPI · MediaPipe · OpenCV · NumPy · PyMongo · pytest
**Frontend:** Next.js 16 (App Router) · React 19 · TypeScript · Tailwind CSS 4 · IBM Plex Sans Thai
**CI:** GitHub Actions (pytest, eslint, next build)

## 📂 Project Structure

```
.
├── backend/
│   ├── main.py               # FastAPI server + camera thread
│   ├── posture_engine.py     # Pose analysis, risk scoring, calibration, statistics
│   ├── evaluation/           # วัดความแม่นยำกับข้อมูลที่ติดป้าย (evaluate.py, stats.py)
│   ├── config.example.json   # ค่าเริ่มต้น (config.json จะถูกสร้างเองตอนรันครั้งแรก)
│   ├── requirements.txt
│   ├── requirements-dev.txt
│   └── tests/                # pytest: engine logic + API
├── frontend/
│   └── app/
│       ├── page.tsx          # Live dashboard
│       ├── analytics/        # สถิติรายวัน / สัปดาห์ / เดือน
│       ├── achievements/     # Streaks & badges
│       ├── exercises/        # ท่ายืดเหยียดแนะนำตามสถานะปัจจุบัน
│       ├── settings/         # เกณฑ์แจ้งเตือน, กล้อง, Calibrate
│       ├── components/       # Navbar, UI ที่ใช้ร่วมกัน (ui.tsx), ชุดไอคอน (icons.tsx)
│       ├── globals.css       # สีของธีมขาว/ดำ (CSS variables)
│       └── lib/api.ts        # API base URL + date helpers
└── .github/workflows/ci.yml
```

## 🚀 Getting Started

### 1. Backend

ต้องใช้ **Python 3.11**

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python main.py                  # http://localhost:8000
```

- **MongoDB (optional):** เปิดที่ `mongodb://localhost:27017/` เพื่อเก็บสถิติในฐานข้อมูล `ErgoSideDB`
  (เปลี่ยนได้ด้วย env `MONGO_URI`) ถ้าไม่เปิด ระบบจะบันทึกลง `backend/stats.json`
- ค่าที่ตั้งไว้และผล Calibrate ถูกบันทึกใน `backend/config.json`
- ใช้กล้องตัวที่ `0` เป็นค่าเริ่มต้น เปลี่ยนได้จากหน้า Settings (เลขกล้องหรือ URL ของ IP camera)
- `mediapipe` ถูกล็อกไว้ที่ **0.10.21** เพราะเป็นเวอร์ชันล่าสุดที่ยังมี `mp.solutions.pose`
  (ตั้งแต่ 0.10.30 ถูกถอดออก) และเวอร์ชันนี้ต้องใช้ `numpy < 2` จึงล็อก `numpy==1.26.4` ไว้ด้วย
  ส่วน 0.10.13 ที่เคยใช้ถูกถอดออกจาก PyPI แล้ว
- รัน backend โดยไม่เปิดกล้องได้ด้วย env `POSTURE_DISABLE_CAMERA=1` (ใช้ตอนพัฒนา frontend หรือรันเทสต์)
- **เปลี่ยน port / host:** ใช้ env `PORT` (ค่าเริ่มต้น `8000`) และ `HOST` (ค่าเริ่มต้น `0.0.0.0`) เช่นเมื่อโปรแกรมอื่นใช้ port 8000 อยู่
  แล้วชี้ frontend ไปที่ port ใหม่ด้วย `NEXT_PUBLIC_API_BASE` ใน `frontend/.env.local`
  ```powershell
  $env:PORT = "8001"; python main.py        # macOS/Linux: PORT=8001 python main.py
  ```
- `HOST=0.0.0.0` เปิดให้เครื่องอื่นในเครือข่ายเดียวกันเข้าถึงได้ **รวมถึงภาพจากกล้องที่ `/video_feed`**
  ถ้าใช้บนเครื่องเดียว หรือใช้ Wi-Fi สาธารณะ ให้ตั้ง `HOST=127.0.0.1`

### 2. Frontend

```bash
cd frontend
npm install
npm run dev                     # http://localhost:3000
```

ถ้า backend ไม่ได้อยู่ที่ `http://localhost:8000` ให้คัดลอก `.env.example` เป็น `.env.local` แล้วแก้ `NEXT_PUBLIC_API_BASE`

### 3. ใช้งาน
1. วางกล้องด้านข้างลำตัว ให้เห็น หู ไหล่ และสะโพก
2. กด **Calibrate** แล้วนั่งตัวตรงตามปกติ 5 วินาที
3. ดูสถานะแบบ Real-time ที่ Dashboard และสถิติย้อนหลังที่ Analytics

## 🔌 API

| Endpoint | หน้าที่ |
| :--- | :--- |
| `GET /video_feed` | ภาพจากกล้องพร้อมโครงร่างท่าทาง (MJPEG) |
| `GET /status` | สถานะท่านั่ง, risk score, ค่าของแต่ละตัวชี้วัด, `cva_angle` และ `camera_side_on` (กล้องมองจากด้านข้างหรือไม่) |
| `GET /health` | สถานะ backend, กล้อง และที่เก็บข้อมูล (mongodb / json) |
| `POST /calibrate` | เริ่ม Calibrate 5 วินาที |
| `GET /settings`, `POST /settings` | ดูและปรับเกณฑ์แจ้งเตือน (`slump_threshold`, `fhp_threshold`) |
| `POST /camera` | เปลี่ยนกล้อง (`{"source": "1"}` หรือ URL) |
| `GET /statistics` | เวลาที่อยู่ในแต่ละสถานะของวันนี้ |
| `GET /history` | สถิติทุกวัน พร้อม ergonomic score และสัดส่วนแต่ละสถานะ |

เอกสาร API แบบ interactive: `http://localhost:8000/docs`

## 🧪 Tests

```bash
cd backend
pip install -r requirements-dev.txt
pytest -q
```

ทดสอบ risk score, state machine, การ Calibrate, การบันทึก config, การขึ้นวันใหม่หลังเที่ยงคืน, fallback เมื่อไม่มี MongoDB และ API ทุก endpoint (ไม่ต้องใช้กล้อง)

```bash
cd frontend
npm run lint && npm run build
```

### วัดความแม่นยำ

```bash
cd backend
python -m evaluation.evaluate --labels eval-data/labels.csv --out eval-report
```

ใช้วิดีโอหรือรูปท่านั่งที่ติดป้ายไว้ (`good` / `slouch` / `forward_head` ...) แล้วรายงาน Accuracy, Precision, Recall,
Specificity, F1, Cohen's κ พร้อมช่วงความเชื่อมั่น 95%, ROC AUC ของแต่ละตัวชี้วัด และความคลาดเคลื่อนของมุม
(MAE, Bland-Altman, ICC) ถ้ามีมุมที่วัดด้วยมือ ดูวิธีเก็บข้อมูลและงานวิจัยที่ใช้อ้างอิงใน
[backend/evaluation/README.md](backend/evaluation/README.md)

## 👥 Credits

โปรเจกต์ทีม KKBS — หน้าเว็บ Dashboard พัฒนาต่อจาก
[kittanu-t/Postureproject_KKBS_frontend](https://github.com/kittanu-t/Postureproject_KKBS_frontend)
ซึ่งนำมารวมไว้ในโฟลเดอร์ `frontend/` ของ repo นี้
