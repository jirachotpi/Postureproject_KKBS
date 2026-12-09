# NangTrong (นั่งตรง) — AI Posture Monitor

ระบบตรวจจับท่านั่งแบบ Real-time จากกล้องด้านข้าง เพื่อป้องกันอาการ **Office Syndrome**
ใช้ **MediaPipe Pose** หาจุดข้อต่อ คำนวณ **Weighted Risk Score (0–100)** จาก 4 ตัวชี้วัด
แล้วแสดงผลผ่าน **Dashboard (Next.js)** พร้อมสถิติย้อนหลัง, Streaks และท่ายืดเหยียด

*Real-time side-view posture monitoring: MediaPipe pose estimation → personalised risk scoring → FastAPI → Next.js dashboard.*

![CI](https://github.com/jirachotpi/Postureproject_KKBS/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

![NangTrong dashboard](docs/screenshots/dashboard-th.png)

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/dashboard-en-dark.png" alt="Dashboard in English, dark theme"><br><sub>English · dark theme</sub></td>
    <td width="50%"><img src="docs/screenshots/setup-guide.png" alt="First-run setup guide"><br><sub>Setup guide: บอกว่ากล้องมองเฉียง</sub></td>
  </tr>
  <tr>
    <td><img src="docs/screenshots/analytics.png" alt="Analytics page"><br><sub>สถิติรายวัน</sub></td>
    <td><img src="docs/screenshots/streaks.png" alt="Streaks and badges"><br><sub>ความต่อเนื่องและเหรียญรางวัล</sub></td>
  </tr>
  <tr>
    <td colspan="2"><img src="docs/screenshots/exercises.png" alt="Exercises page"><br><sub>ท่ายืดเหยียด 9 ท่าพร้อมตัวจับเวลา</sub></td>
  </tr>
</table>

<sub>ภาพหน้าจอจากข้อมูลตัวอย่าง: ภาพกล้องเป็นเฟรมจำลองที่วาดด้วยโค้ด overlay ตัวจริงของ backend และสถิติเป็นข้อมูลสุ่ม 1 เดือน</sub>

---

## ✨ Features

| | |
| :--- | :--- |
| 🎥 **Live posture tracking** | วาดโครงร่างบนภาพกล้อง สีของกระดูกแต่ละส่วนเปลี่ยนตามสถานะของตัวชี้วัดนั้น |
| 📊 **Weighted Risk Score** | รวม 4 ตัวชี้วัด: คอยื่น (Forward Head) 30% · หลังค่อม (Slump) 35% · ยกแขน 20% · ไหล่เอียง 15% |
| 🎯 **Personal calibration** | นั่งปกติ 5 วินาที ระบบเรียนรู้ค่าเฉลี่ยและส่วนเบี่ยงเบนของแต่ละคน แล้วตั้งเกณฑ์ใหม่ (mean + k·σ) โดยไม่ต่ำกว่าเกณฑ์มาตรฐาน |
| 🔔 **Alerts** | เมื่อนั่งผิดท่าถึงระดับ BAD และ CRITICAL จะมีเสียงเตือน แจ้งเตือนบนเดสก์ท็อป (ถ้าอนุญาต) และชื่อแท็บเปลี่ยน แล้วเตือนซ้ำตามช่วงเวลาที่ตั้งไว้ ทำงานทุกหน้าตราบที่เปิดแท็บ NangTrong ไว้ |
| 🔒 **Private by default** | backend รับการเชื่อมต่อจากเครื่องนี้เท่านั้น ภาพจากกล้องไม่ออกนอกเครื่อง เว็บอื่นอ่านภาพหรือเปลี่ยนค่าไม่ได้ |
| ⏱️ **Time-buffered states** | GOOD → WARNING → BAD → CRITICAL ตามระยะเวลาที่นั่งผิดท่าต่อเนื่อง ไม่แจ้งเตือนจากการขยับชั่วคราว |
| 🧍 **Auto side & stand detection** | เลือกด้านซ้าย/ขวาที่กล้องเห็นชัดกว่าอัตโนมัติ หยุดนับเวลาเมื่อผู้ใช้ลุกขึ้นยืน และเตือนเมื่อกล้องไม่ได้มองจากด้านข้างตรงๆ |
| 📈 **Analytics & Streaks** | สถิติรายวัน/สัปดาห์/เดือน, Ergonomic score, ปฏิทิน Streak และ Achievement badges |
| 💾 **Works with or without MongoDB** | เก็บสถิติใน MongoDB ถ้าเชื่อมต่อได้ ถ้าไม่ได้จะบันทึกลง `backend/stats.json` แทน |
| 🧭 **Setup guide** | ครั้งแรกที่เปิด Dashboard จะมีขั้นตอนเริ่มต้น 4 ขั้น (กล้อง → วางกล้องด้านข้าง → ปรับเทียบ → การแจ้งเตือน) แต่ละขั้นเช็กจากข้อมูลจริง เช่น บอกว่ากล้องมองเฉียงหรือยังไม่เห็นคน |
| 🇹🇭 **ไทย / English** | สลับภาษาได้จาก Navbar ระบบจำค่าที่เลือกไว้ ถ้ายังไม่เคยเลือก จะใช้ภาษาตามเบราว์เซอร์ |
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
│       ├── components/       # Navbar, PostureAlerts, SetupGuide, UI ที่ใช้ร่วมกัน (ui.tsx), ชุดไอคอน (icons.tsx)
│       ├── globals.css       # สีของธีมขาว/ดำ (CSS variables)
│       └── lib/              # api.ts (API + date helpers), alerts.ts, preferences.ts, i18n.ts (ไทย/English)
└── .github/workflows/ci.yml
```

## 🚀 Getting Started

ต้องใช้ **Python 3.11** และ **Node.js 20 ขึ้นไป**

### 1. ติดตั้ง (ครั้งแรกครั้งเดียว)

```powershell
python -m venv .venv
.venv\Scripts\activate                  # macOS/Linux: source .venv/bin/activate
pip install -r backend/requirements.txt
cd frontend; npm install; npm run build; cd ..
```

`npm run build` สร้างหน้าเว็บเป็นไฟล์ไว้ที่ `frontend/out` ให้ backend เปิดให้เอง ถ้าแก้โค้ด frontend ต้อง build ใหม่

### 2. เปิดใช้งาน

```powershell
cd backend
python main.py --open                    # เปิด http://localhost:8000 ในเบราว์เซอร์
```

โปรแกรมเดียวทำทั้งกล้อง API และหน้าเว็บ (ไม่ต้องใส่ `--open` ถ้าไม่ต้องการให้เปิดเบราว์เซอร์เอง)

ครั้งแรกที่เปิด Dashboard จะมีการ์ด **เริ่มต้นใช้งาน** พาทำทีละขั้น:

1. เชื่อมต่อกล้อง (เลือกกล้องหรือใส่ URL ในหน้าตั้งค่า)
2. วางกล้องด้านข้างลำตัว ห่าง 1–1.5 เมตร สูงระดับไหล่ ให้เห็น หู ไหล่ และสะโพก
3. กด **ปรับเทียบ** แล้วนั่งหลังตรงนิ่งๆ 5 วินาที
4. (ไม่บังคับ) อนุญาตการแจ้งเตือนบนเดสก์ท็อป แล้วกด **ทดสอบการแจ้งเตือน** ในหน้าตั้งค่า

จากนั้นเปิดแท็บ NangTrong ทิ้งไว้แล้วทำงานตามปกติ ระบบจะเตือนเมื่อนั่งผิดท่านานเกินไป
ซ่อนการ์ดได้ด้วยปุ่ม **ซ่อน** และเปิดกลับได้จากแถบ "ควรปรับเทียบก่อนใช้งาน" ถ้ายังไม่ได้ปรับเทียบ

**ข้อจำกัดของการแจ้งเตือน:** ต้องเปิดแท็บ NangTrong ไว้ (ย่อหน้าต่างหรือสลับไปแท็บอื่นได้)
เบราว์เซอร์อนุญาตให้เล่นเสียงหลังจากคลิกบนหน้าเว็บแล้วอย่างน้อยหนึ่งครั้ง และแท็บที่อยู่เบื้องหลังนานๆ อาจตรวจสถานะแค่นาทีละครั้ง

### ตั้งค่าเพิ่มเติม

- **MongoDB (optional):** เปิดที่ `mongodb://localhost:27017/` เพื่อเก็บสถิติในฐานข้อมูล `ErgoSideDB`
  (เปลี่ยนได้ด้วย env `MONGO_URI`) ถ้าไม่เปิด ระบบจะบันทึกลง `backend/stats.json`
- ค่าที่ตั้งไว้และผล Calibrate ถูกบันทึกใน `backend/config.json`
- ใช้กล้องตัวที่ `0` เป็นค่าเริ่มต้น เปลี่ยนได้จากหน้า Settings: เลขกล้อง (0–99) หรือ URL ของ IP camera / DroidCam
  (`http://`, `https://`, `rtsp://`) ระบบไม่รับ path ของไฟล์
- `mediapipe` ถูกล็อกไว้ที่ **0.10.21** เพราะเป็นเวอร์ชันล่าสุดที่ยังมี `mp.solutions.pose`
  (ตั้งแต่ 0.10.30 ถูกถอดออก) และเวอร์ชันนี้ต้องใช้ `numpy < 2` จึงล็อก `numpy==1.26.4` ไว้ด้วย
  ส่วน 0.10.13 ที่เคยใช้ถูกถอดออกจาก PyPI แล้ว
- รัน backend โดยไม่เปิดกล้องได้ด้วย env `POSTURE_DISABLE_CAMERA=1` (ใช้ตอนพัฒนา frontend หรือรันเทสต์)
- **เปลี่ยน port:** env `PORT` (ค่าเริ่มต้น `8000`) เช่นเมื่อโปรแกรมอื่นใช้ port 8000 อยู่ หน้าเว็บที่ build แล้วจะเรียก API จาก port เดียวกันเอง
  ```powershell
  $env:PORT = "8001"; python main.py       # macOS/Linux: PORT=8001 python main.py
  ```

| env | ค่าเริ่มต้น | ใช้ทำอะไร |
| :-- | :-- | :-- |
| `HOST` | `127.0.0.1` | รับการเชื่อมต่อจากเครื่องนี้เท่านั้น `0.0.0.0` เปิดให้เครื่องอื่นในเครือข่ายเข้าได้ **รวมถึงภาพจากกล้อง** และเปลี่ยนค่าได้โดยไม่ต้องล็อกอิน |
| `ALLOWED_HOSTS` | – | ชื่อโฮสต์เพิ่มเติมที่ยอมรับ (คั่นด้วย `,`) นอกจาก `localhost` และ `127.0.0.1` |
| `CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | เว็บที่เรียก API ข้าม origin ได้ (หน้าเว็บตอน `npm run dev`) |
| `FRONTEND_DIR` | `frontend/out` | โฟลเดอร์หน้าเว็บที่ build แล้ว |

### พัฒนา frontend

เปิด 2 เทอร์มินัล:

```powershell
cd backend; python main.py               # เทอร์มินัลที่ 1: API ที่ http://localhost:8000
```

```powershell
cd frontend; npm run dev                 # เทอร์มินัลที่ 2: http://localhost:3000 (hot reload)
```

ตอน `npm run dev` หน้าเว็บเรียก API ที่ `http://localhost:8000` ถ้า backend อยู่ที่อื่น ให้คัดลอก `.env.example` เป็น `.env.local` แล้วแก้ `NEXT_PUBLIC_API_BASE`
(ค่านี้ใช้เฉพาะตอน dev หน้าเว็บที่ build แล้วเรียก API จากเซิร์ฟเวอร์ที่เปิดหน้านั้นเสมอ)

## 🔌 API

| Endpoint | หน้าที่ |
| :--- | :--- |
| `GET /video_feed` | ภาพจากกล้องพร้อมโครงร่างท่าทาง (MJPEG) |
| `GET /status` | สถานะท่านั่ง, risk score, ค่าของแต่ละตัวชี้วัด, `cva_angle` และ `camera_side_on` (กล้องมองจากด้านข้างหรือไม่) |
| `GET /health` | สถานะ backend, กล้อง และที่เก็บข้อมูล (mongodb / json) |
| `POST /calibrate` | เริ่ม Calibrate 5 วินาที |
| `GET /settings`, `POST /settings` | ดูและปรับเกณฑ์แจ้งเตือน (`slump_threshold`, `fhp_threshold`) เบราว์เซอร์ที่เปิด `/settings` ตรงๆ จะถูกพาไปหน้า Settings (`/settings/`) |
| `POST /camera` | เปลี่ยนกล้อง (`{"source": "1"}` หรือ URL แบบ http(s) / rtsp) |
| `GET /statistics` | เวลาที่อยู่ในแต่ละสถานะของวันนี้ |
| `GET /history` | สถิติทุกวัน พร้อม ergonomic score และสัดส่วนแต่ละสถานะ |
| `GET /` | หน้าเว็บที่ build แล้ว (`frontend/out`) |

เอกสาร API แบบ interactive: `http://localhost:8000/docs`

## 🧪 Tests

```bash
cd backend
pip install -r requirements-dev.txt
pytest -q
```

ทดสอบ risk score, state machine, การ Calibrate, การบันทึก config, การขึ้นวันใหม่หลังเที่ยงคืน, fallback เมื่อไม่มี MongoDB, API ทุก endpoint, การกันโฮสต์และ CORS ที่ไม่รู้จัก, การไม่รับไฟล์เป็นแหล่งกล้อง และการเปิดหน้าเว็บที่ build แล้ว (ไม่ต้องใช้กล้อง)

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

## 📄 License

[MIT](LICENSE)
