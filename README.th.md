<div align="center">

# NangTrong (นั่งตรง) — ระบบตรวจท่านั่งแบบเรียลไทม์ด้วย AI

**ตรวจท่านั่งจากกล้องด้านข้างด้วย MediaPipe Pose คิดคะแนนความเสี่ยงแบบถ่วงน้ำหนักที่ปรับตามแต่ละคน แจ้งเตือนบนเดสก์ท็อป พร้อม FastAPI และแดชบอร์ด Next.js 16 สองภาษา**

[![English](https://img.shields.io/badge/README-English-blue?style=for-the-badge)](README.md)
[![ภาษาไทย](https://img.shields.io/badge/README-ภาษาไทย-orange?style=for-the-badge)](README.th.md)
[![Accuracy Evaluation](https://img.shields.io/badge/Accuracy_Evaluation-Kaggle_%2B_Pexels-8b5cf6?style=for-the-badge)](backend/evaluation/README.md)
[![Portfolio](https://img.shields.io/badge/More_Projects-%40jirachotpi-181717?style=for-the-badge&logo=github)](https://github.com/jirachotpi)

![Python](https://img.shields.io/badge/Python_3.11-3776AB?logo=python&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe_Pose-0097A7?logo=google&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![MongoDB](https://img.shields.io/badge/MongoDB_(optional)-47A248?logo=mongodb&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js_16-000000?logo=nextdotjs&logoColor=white)
![React](https://img.shields.io/badge/React_19-61DAFB?logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white)
![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS_v4-06B6D4?logo=tailwindcss&logoColor=white)
[![CI](https://github.com/jirachotpi/Postureproject_KKBS/actions/workflows/ci.yml/badge.svg)](https://github.com/jirachotpi/Postureproject_KKBS/actions/workflows/ci.yml)

<br />
<br />

<img src="docs/assets/th/dashboard.png" alt="แดชบอร์ดตรวจท่านั่งของ NangTrong (ภาษาไทย)" width="94%" />
<p><em>ตรวจท่านั่งจากด้านข้างแบบเรียลไทม์: โครงร่างเปลี่ยนสีตามสถานะของแต่ละตัวชี้วัด คะแนนความเสี่ยง 0–100 และค่าคอยื่น หลังค่อม การยกแขน และไหล่เอียง</em></p>

</div>

---

## ภาพรวม

**ระบบตรวจท่านั่งแบบเรียลไทม์เพื่อป้องกันออฟฟิศซินโดรม** ดูท่านั่งจากกล้องที่วางด้านข้าง และทำงานบนเครื่องของคุณทั้งหมด:

1. **ตัวประมวลผลท่าทางและความเสี่ยง (`posture_engine.py`):** MediaPipe Pose หาตำแหน่งหู ไหล่ สะโพก ศอก และข้อมือ จากด้านที่กล้องเห็นชัดกว่า คิดคะแนน 4 ตัวชี้วัดเป็น 0–100 แล้วรวมเป็น **คะแนนความเสี่ยงแบบถ่วงน้ำหนัก** และมี **การปรับเทียบ 5 วินาที** เพื่อตั้งเกณฑ์ให้เข้ากับแต่ละคน
2. **แจ้งเตือนตามระยะเวลา:** สถานะจะไล่ขึ้น **GOOD → WARNING → BAD → CRITICAL** เมื่อนั่งผิดท่าต่อเนื่อง 15 / 30 / 60 วินาที การขยับตัวชั่วครู่จึงไม่ทำให้เตือน เมื่อถึง BAD และ CRITICAL เบราว์เซอร์จะส่งเสียง แจ้งเตือนบนเดสก์ท็อป และเปลี่ยนชื่อแท็บ แล้วเตือนซ้ำตามช่วงเวลาที่ตั้งไว้
3. **FastAPI และแดชบอร์ด:** คำสั่งเดียวเปิดทั้งภาพจากกล้อง (MJPEG), JSON API และแดชบอร์ด **Next.js 16** ที่ build แล้ว มีสถิติรายวัน ความต่อเนื่องและเหรียญรางวัล ท่ายืดเหยียด ขั้นตอนเริ่มต้นใช้งาน ปุ่มสลับ **ไทย / English** และธีมสว่าง / มืด
4. **เป็นส่วนตัวตั้งแต่ต้น:** เซิร์ฟเวอร์รับการเชื่อมต่อที่ `127.0.0.1` เท่านั้น ไม่รับโฮสต์ที่ไม่รู้จักหรือคำขอข้ามเว็บ และภาพจากกล้องไม่ออกนอกเครื่อง สถิติเก็บใน MongoDB ถ้าเปิดอยู่ ถ้าไม่ได้เปิดจะบันทึกลงไฟล์ JSON ในเครื่อง

> **การวัดความแม่นยำและที่มาของเกณฑ์:** [**backend/evaluation/README.md**](backend/evaluation/README.md)
> **โปรเจกต์ AI และ Computer Vision อื่นๆ:** [**@jirachotpi บน GitHub**](https://github.com/jirachotpi)

---

## ตัวชี้วัดท่านั่งและการคิดคะแนนความเสี่ยง

### 1. ตัวชี้วัดจากมุมด้านข้าง

| ตัวชี้วัด | น้ำหนัก | วิธีวัด |
| :--- | :---: | :--- |
| **คอยื่น (FHP)** | 30% | ระยะแนวนอนจากหูถึงไหล่ ÷ ความยาวลำตัวตอนปรับเทียบ |
| **หลังค่อม (Slump)** | 35% | มุมที่เส้นไหล่–สะโพกเอนไปข้างหน้าจากแนวตั้ง (เอนพิงพนักไปข้างหลังนับเป็น 0) |
| **ยกแขน (Arm Raise)** | 20% | มุมสะโพก–ไหล่–ศอก |
| **ไหล่เอียง (Shoulder Symmetry)** | 15% | ความต่างความสูงของไหล่ซ้าย–ขวา ÷ ความยาวลำตัว |

### 2. คะแนนความเสี่ยงแบบถ่วงน้ำหนัก

ค่าของแต่ละตัวชี้วัด $x$ ถูกแปลงเป็นคะแนนแบบเส้นตรงเป็นช่วง ระหว่างเกณฑ์เตือน $w$ และเกณฑ์วิกฤต $c$ แล้วถ่วงน้ำหนักรวมกัน:

```math
s(x) = \begin{cases} 50 \cdot \dfrac{x}{w} & x \le w \\[6pt] 50 + 50 \cdot \min\left(\dfrac{x - w}{c - w},\ 1\right) & x > w \end{cases}, \qquad R = \sum_{m} \frac{W_m}{100} \, s_m(x_m)
```

การปรับเทียบจะบันทึกท่านั่งหลังตรง 5 วินาที แล้วตั้งเกณฑ์แต่ละตัวเป็น $\max(\text{ค่าเริ่มต้น},\ \mu + k\sigma)$ เกณฑ์เฉพาะตัวจึงไม่เข้มกว่าค่าเริ่มต้น

### 3. สถานะท่านั่งตามระยะเวลา

| สถานะ | เงื่อนไข | สิ่งที่ระบบทำ |
| :--- | :--- | :--- |
| **GOOD (ท่าดี)** | $R \le 33$ หรือผิดท่าไม่ถึง 15 วินาที | สถานะสีเขียว นับเวลาเป็นท่าดี |
| **WARNING (เริ่มผิดท่า)** | $R \gt 33$ ต่อเนื่อง $\ge 15$ วินาที | สถานะสีเหลืองและคำแนะนำบนแดชบอร์ด |
| **BAD (ผิดท่า)** | $R \gt 33$ ต่อเนื่อง $\ge 30$ วินาที | เสียงเตือน 2 จังหวะ แจ้งเตือนบนเดสก์ท็อป และเปลี่ยนชื่อแท็บ |
| **CRITICAL (ผิดท่ามาก)** | $R \gt 33$ ต่อเนื่อง $\ge 60$ วินาที | เสียงเตือน 3 จังหวะ แจ้งเตือนให้ลุกพัก และแนะนำท่ายืด |
| **AWAY / ยืน** | ไม่พบคน หรือผู้ใช้ลุกขึ้นยืน | หยุดจับเวลาและรีเซ็ตการเตือน |

```mermaid
flowchart LR
    A["เว็บแคม / IP Camera"] --> B["OpenCV Camera Thread"]
    B --> C["MediaPipe Pose\n(ด้านที่เห็นชัดกว่า)"]
    C --> D["4 ตัวชี้วัด\n+ เกณฑ์เฉพาะตัว"]
    D --> E["คะแนนความเสี่ยง\n+ สถานะตามระยะเวลา"]
    E -->|MJPEG + JSON| F["FastAPI"]
    E --> G[("MongoDB หรือ stats.json")]
    F --> H["แดชบอร์ด Next.js\nเสียง / แจ้งเตือนเดสก์ท็อป"]
```

### 4. ความแม่นยำกับข้อมูลมุมข้างที่ติดป้ายไว้

เกณฑ์เริ่มต้นตั้งจากชุดข้อมูล Kaggle Side-View 3-Keypoint ด้วยกฎตายตัว (เกณฑ์เตือน = เปอร์เซ็นไทล์ที่ 90 ของภาพท่าดี, เกณฑ์วิกฤต = เปอร์เซ็นไทล์ที่ 90 ของภาพท่าไม่ดี) แล้วทดสอบกับข้อมูลที่ไม่ได้ใช้ตั้งเกณฑ์ ผลรายเฟรม เฉพาะภาพที่ถ่ายจากด้านข้าง:

| ชุดข้อมูล | ใช้ตั้งเกณฑ์ | n | Recall | Specificity | Cohen's κ (เดิม → ใหม่) |
| :--- | :---: | ---: | ---: | ---: | :--- |
| Kaggle Side-View 3-Keypoint | ใช่ | 256 | 0.85 | 0.84 | 0.08 → 0.67 |
| Kaggle 4-Class (นับ `leaning_backward` เป็นท่าดี) | ไม่ | 409 | 0.76 | 0.96 | 0.41 → 0.73 |
| คลิป Pexels 5 คลิป (ติดป้ายเอง) | ไม่* | 139 | 0.98 | 1.00 | 0.72 → 0.88 |

\* เห็นผลของ Pexels ก่อนเลือกเกณฑ์ความเสี่ยง 33 ชุด 4-class จึงเป็นชุดทดสอบที่อิสระจริง

**ข้อจำกัด:** ชุดที่ใช้ตั้งเกณฑ์มีราว 6 คนในห้องคล้ายกัน และชุด 4-class เป็นภาพสต็อกปนกัน ต้องวัดกับคลิปที่อัดจากผู้เข้าร่วมหลายคนก่อนนำตัวเลขเหล่านี้ไปอ้างเป็นความแม่นยำทางคลินิก และการวัดไหล่เอียงจากด้านข้างเชื่อถือได้น้อยกว่าการวัดจากด้านหน้า

---

## หน้าต่างๆ ของแอป

| Route | หน้า | ความสามารถหลัก |
| :--- | :--- | :--- |
| `/` | **แดชบอร์ด** | ภาพจากกล้องพร้อมโครงร่าง เกจคะแนนความเสี่ยง คะแนนแต่ละตัวชี้วัด เตือนเมื่อกล้องมองเฉียง และขั้นตอนเริ่มต้น 4 ขั้น |
| `/analytics` | **สถิติ** | คะแนนวันนี้ แนวโน้ม 7 / 30 วัน สัดส่วนเวลาในแต่ละสถานะ และรายละเอียดรายวัน |
| `/achievements` | **ความต่อเนื่อง** | ความต่อเนื่องปัจจุบันและสูงสุด ปฏิทินท่านั่ง 28 วัน และเหรียญรางวัล 13 เหรียญ ระดับทองแดง / เงิน / ทอง / แพลทินัม |
| `/exercises` | **ท่ายืดเหยียด** | ท่ายืดคอ ไหล่ และหลังส่วนบน 9 ท่า พร้อมวิธีทำทีละขั้นและตัวจับเวลา |
| `/settings` | **ตั้งค่า** | เกณฑ์หลังค่อมและคอยื่น เสียงและการแจ้งเตือนเดสก์ท็อป ช่วงเวลาเตือนซ้ำ แหล่งกล้อง และการปรับเทียบ |

---

## ตัวอย่างหน้าจอ (ภาษาไทย)

ภาพหน้าจอใช้ข้อมูลตัวอย่าง ภาพกล้องเป็นเฟรมจำลองที่วาดด้วยโค้ดวาดโครงร่างและ HUD ตัวจริงของ backend (ไม่มีคนจริง) และสถิติเป็นข้อมูลที่สร้างขึ้น 1 เดือน

### 1. ขั้นตอนเริ่มต้นใช้งานและธีมมืด (`/`)
<div align="center">
  <img src="docs/assets/th/setup-guide.png" alt="ขั้นตอนเริ่มต้นใช้งาน เตือนว่ากล้องมองเฉียง" width="48%" />
  <img src="docs/assets/th/dashboard-dark.png" alt="แดชบอร์ดในธีมมืด" width="48%" />
</div>

### 2. สถิติและความต่อเนื่อง (`/analytics` และ `/achievements`)
<div align="center">
  <img src="docs/assets/th/analytics.png" alt="หน้าสถิติ" width="48%" />
  <img src="docs/assets/th/streaks.png" alt="หน้าความต่อเนื่องและเหรียญรางวัล" width="48%" />
</div>

### 3. ท่ายืดเหยียดและการตั้งค่า (`/exercises` และ `/settings`)
<div align="center">
  <img src="docs/assets/th/exercises.png" alt="หน้าท่ายืดเหยียด" width="48%" />
  <img src="docs/assets/th/settings.png" alt="หน้าตั้งค่า" width="48%" />
</div>

---

## โครงสร้าง Repository

```text
Postureproject_KKBS/
├── backend/                        # FastAPI + MediaPipe Pose + OpenCV camera thread
│   ├── main.py                     # API, ภาพ MJPEG, กันโฮสต์/CORS, เปิดแดชบอร์ดที่ build แล้ว
│   ├── posture_engine.py           # ตัวชี้วัด, คะแนนความเสี่ยง, การปรับเทียบ, state machine, สถิติ
│   ├── evaluation/                 # วัดความแม่นยำ (Accuracy, F1, κ, ROC AUC, Bland-Altman, PCK)
│   ├── tests/                      # pytest: logic ของ engine และ API ทุก route (ไม่ต้องใช้กล้อง)
│   ├── config.example.json         # เกณฑ์เริ่มต้น (config.json สร้างเองตอนรันครั้งแรก)
│   ├── requirements.txt            # dependencies (mediapipe 0.10.21, numpy 1.26.4)
│   └── requirements-dev.txt        # เพิ่ม pytest และ httpx
├── frontend/                       # Next.js 16 + React 19 + TypeScript + Tailwind CSS v4 (static export)
│   ├── public/demo/                # ภาพกล้องสำหรับโหมดเดโม วาดด้วยโค้ด overlay ของ backend
│   ├── scripts/                    # แก้ไฟล์ prefetch ของ Next 16 หลัง build สำหรับ static host
│   └── app/
│       ├── page.tsx                # แดชบอร์ด
│       ├── analytics/              # สถิติรายวัน / สัปดาห์ / เดือน
│       ├── achievements/           # ความต่อเนื่องและเหรียญรางวัล
│       ├── exercises/              # ท่ายืดเหยียด
│       ├── settings/               # เกณฑ์, การแจ้งเตือน, กล้อง, การปรับเทียบ
│       ├── components/             # Navbar, PostureAlerts, SetupGuide, UI ที่ใช้ร่วมกัน, ชุดไอคอน
│       └── lib/                    # API client, โหมดเดโม, การแจ้งเตือน, การตั้งค่า, i18n (ไทย / English)
├── docs/assets/                    # ภาพหน้าจอ (en / th)
├── .github/workflows/ci.yml        # pytest, eslint, next build
├── README.md                       # เอกสารภาษาอังกฤษ
└── README.th.md                    # เอกสารภาษาไทย
```

---

## เริ่มต้นใช้งาน

ต้องใช้ **Python 3.11** และ **Node.js 20 ขึ้นไป**

### 1. ติดตั้ง (ครั้งแรกครั้งเดียว)

```bash
git clone https://github.com/jirachotpi/Postureproject_KKBS.git
cd Postureproject_KKBS

python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r backend/requirements.txt

cd frontend && npm install && npm run build && cd ..
```

`npm run build` สร้างแดชบอร์ดไว้ที่ `frontend/out` ให้ backend เปิดให้ ถ้าแก้โค้ด frontend ต้อง build ใหม่

### 2. เปิดใช้งาน

```bash
cd backend
python main.py --open        # กล้อง API และแดชบอร์ดที่ http://localhost:8000
```

ครั้งแรกที่เปิดแดชบอร์ด จะมีการ์ด **เริ่มต้นใช้งาน** พาทำ 4 ขั้น:

1. เชื่อมต่อกล้อง (เลือกเลขกล้อง หรือใส่ URL ของ IP camera / DroidCam ในหน้าตั้งค่า)
2. วางกล้องด้านข้างลำตัว ห่าง 1–1.5 เมตร สูงระดับไหล่ ให้เห็นหู ไหล่ และสะโพก
3. กด **ปรับเทียบ** แล้วนั่งหลังตรงนิ่งๆ 5 วินาที
4. ไม่บังคับ: อนุญาตการแจ้งเตือนบนเดสก์ท็อป แล้วกด **ทดสอบการแจ้งเตือน** ในหน้าตั้งค่า

จากนั้นเปิดแท็บ NangTrong ทิ้งไว้แล้วทำงานตามปกติ การแจ้งเตือนต้องเปิดแท็บไว้ (ย่อหน้าต่างหรืออยู่เบื้องหลังได้) และเบราว์เซอร์จะเล่นเสียงได้หลังจากคลิกบนหน้าเว็บอย่างน้อยหนึ่งครั้ง

### 3. ตั้งค่าเพิ่มเติม

| ตัวแปร | ค่าเริ่มต้น | ใช้ทำอะไร |
| :--- | :--- | :--- |
| `PORT` | `8000` | port ของเซิร์ฟเวอร์ |
| `HOST` | `127.0.0.1` | รับการเชื่อมต่อจากเครื่องนี้เท่านั้น ถ้าตั้งเป็น `0.0.0.0` เครื่องอื่นในเครือข่ายจะเห็นภาพจากกล้องและเปลี่ยนค่าได้โดยไม่ต้องล็อกอิน |
| `ALLOWED_HOSTS` | – | ชื่อโฮสต์เพิ่มเติมที่ยอมรับ คั่นด้วย `,` |
| `CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | เว็บที่เรียก API ข้าม origin ได้ (หน้าเว็บตอน dev) |
| `MONGO_URI` | `mongodb://localhost:27017/` | เก็บสถิติในฐานข้อมูล `ErgoSideDB` ถ้าเชื่อมต่อไม่ได้จะบันทึกลง `backend/stats.json` |
| `POSTURE_DISABLE_CAMERA` | – | ตั้งเป็น `1` เพื่อรันโดยไม่เปิดเว็บแคม (ตอนรันเทสต์หรือพัฒนา frontend) |
| `FRONTEND_DIR` | `frontend/out` | โฟลเดอร์แดชบอร์ดที่ build แล้ว |

`mediapipe` ล็อกไว้ที่ **0.10.21** เพราะเป็นเวอร์ชันล่าสุดที่ยังมี `mp.solutions.pose` และต้องใช้ `numpy < 2`

### 4. พัฒนา frontend

```bash
# เทอร์มินัลที่ 1: API ที่ http://localhost:8000
cd backend && python main.py

# เทอร์มินัลที่ 2: hot reload ที่ http://localhost:3000
cd frontend && npm run dev
```

### 5. โหมดเดโม (ไม่ต้องใช้กล้องหรือ backend)

```bash
cd frontend
NEXT_PUBLIC_DEMO_MODE=true npm run dev
# Windows PowerShell: $env:NEXT_PUBLIC_DEMO_MODE="true"; npm run dev
```

แดชบอร์ดจะตอบ API ทุกตัวในเบราว์เซอร์ด้วยข้อมูลจำลอง (`app/lib/demo.ts`) ท่านั่งจะเปลี่ยนจากท่าดีเป็นหลังค่อมทุกราว 80 วินาทีเพื่อให้เห็นการแจ้งเตือน และมีประวัติที่สร้างขึ้น 1 เดือนในหน้าสถิติและความต่อเนื่อง ทุกหน้ามีแถบบอกว่าเป็นข้อมูลจำลอง

เมื่อ build บน Vercel โหมดเดโมจะเปิดเอง: import repo นี้บน Vercel แล้วตั้ง **Root Directory** เป็น `frontend` ไม่ต้องตั้งค่าอื่น

---

## API

| Endpoint | หน้าที่ |
| :--- | :--- |
| `GET /video_feed` | ภาพจากกล้องพร้อมโครงร่าง (MJPEG) |
| `GET /status` | สถานะท่านั่ง คะแนนความเสี่ยง ค่าของแต่ละตัวชี้วัด และ `camera_side_on` |
| `GET /health` | สถานะ backend กล้อง และที่เก็บข้อมูล |
| `POST /calibrate` | เริ่มปรับเทียบ 5 วินาที |
| `GET /settings` · `POST /settings` | ดูหรือเปลี่ยน `slump_threshold` และ `fhp_threshold` |
| `POST /camera` | เปลี่ยนกล้อง: เลข `0–99` หรือ URL แบบ `http(s)://` / `rtsp(s)://` (ไม่รับ path ของไฟล์) |
| `GET /statistics` | เวลาในแต่ละสถานะของวันนี้ (วินาที) |
| `GET /history` | สถิติทุกวัน พร้อม ergonomic score และสัดส่วนแต่ละสถานะ |

เอกสาร API แบบ interactive: `http://localhost:8000/docs`

---

## การทดสอบและวัดความแม่นยำ

```bash
cd backend
pip install -r requirements-dev.txt
pytest -q                     # engine, การปรับเทียบ, fallback ที่เก็บข้อมูล, API ทุก route, การกันโฮสต์/CORS

cd ../frontend
npm run lint && npm run build

cd ../backend                 # วัดความแม่นยำกับคลิปหรือรูปที่ติดป้ายเอง
python -m evaluation.evaluate --labels eval-data/labels.csv --out eval-report
```

รายงาน Accuracy, Precision, Recall, Specificity, F1 และ Cohen's κ พร้อมช่วงความเชื่อมั่น 95% (สุ่มซ้ำทีละผู้เข้าร่วม) ROC AUC ของแต่ละตัวชี้วัด และ MAE / Bland-Altman / ICC ถ้ามีมุมที่วัดด้วยมือ ดูรูปแบบข้อมูลและงานวิจัยที่ใช้อ้างอิงได้ที่ [backend/evaluation/README.md](backend/evaluation/README.md)

---

## ผู้พัฒนาและลิขสิทธิ์

**Jirachot Pimpalia**
- GitHub: [@jirachotpi](https://github.com/jirachotpi)

เริ่มต้นจากโปรเจกต์ตรวจท่านั่งของทีม KKBS แดชบอร์ดแรกมาจาก [kittanu-t/Postureproject_KKBS_frontend](https://github.com/kittanu-t/Postureproject_KKBS_frontend) ซึ่งรวมเข้ามาไว้ใน `frontend/` และสร้างใหม่แล้ว

> **Copyright © 2026 Jirachot Pimpalia** ซอร์สโค้ดเผยแพร่ภายใต้ [MIT License](LICENSE)
>
> การหาท่าทางใช้ [MediaPipe](https://github.com/google-ai-edge/mediapipe) ของ Google (Apache-2.0) ซึ่งมีสัญญาอนุญาตของตัวเอง การตั้งเกณฑ์ใช้ชุดข้อมูล [Sitting Posture Side-View 3-Keypoint](https://www.kaggle.com/datasets/keyshiftf/iot-sitting-posture-dir2-sideview-3kpt) (CC BY 4.0) และ repo นี้ไม่มีภาพจากชุดข้อมูลใดๆ
