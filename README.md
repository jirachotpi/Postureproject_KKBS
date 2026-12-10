<div align="center">

# NangTrong (นั่งตรง) — Real-Time AI Sitting Posture Monitor

**Side-View Posture Tracking with MediaPipe Pose, a Personalised Weighted Risk Score, Desktop Alerts, FastAPI & a Bilingual Next.js 16 Dashboard**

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

<img src="docs/assets/en/dashboard.png" alt="NangTrong live posture dashboard (English UI)" width="94%" />
<p><em>Live side-view tracking: skeleton coloured by each metric's state, a 0–100 weighted risk score, and per-metric readings for forward head, slump, arm raise and shoulder symmetry.</em></p>

</div>

---

## Overview

A **real-time sitting posture monitor against office syndrome** that watches you from a side-view camera and runs entirely on your own computer:

1. **Pose & Risk Engine (`posture_engine.py`):** MediaPipe Pose finds the ear, shoulder, hip, elbow and wrist on the side the camera sees best. Four ergonomic metrics are scored 0–100 and combined into a **weighted risk score**. A **5-second personal calibration** fits the thresholds to each user.
2. **Time-Buffered Alerts:** posture escalates **GOOD → WARNING → BAD → CRITICAL** only when it stays poor for 15 / 30 / 60 seconds, so a brief lean never triggers an alert. At BAD and CRITICAL the browser plays a sound, shows a desktop notification and changes the tab title, then repeats at the chosen interval.
3. **FastAPI Backend & Dashboard:** one command serves the camera stream (MJPEG), the JSON API and the built **Next.js 16** dashboard, with daily analytics, streaks and badges, guided stretches, a first-run setup guide, a **Thai / English** switch and light / dark themes.
4. **Private by Default:** the server listens on `127.0.0.1` only, rejects unknown hosts and cross-site requests, and keeps every camera frame on the machine. Statistics go to MongoDB when it is running, or to a local JSON file when it is not.

> **Accuracy evaluation & threshold fitting:** [**backend/evaluation/README.md**](backend/evaluation/README.md) (Thai)
> **More AI & Computer Vision Projects:** [**@jirachotpi on GitHub**](https://github.com/jirachotpi)

---

## Posture Metrics & Risk Formulation

### 1. Side-View Ergonomic Metrics

| Metric | Weight | Measurement |
| :--- | :---: | :--- |
| **Forward Head (FHP)** | 30% | Horizontal ear–shoulder distance ÷ torso length at calibration |
| **Slump** | 35% | Forward lean of the shoulder–hip line from vertical (reclining against the chair counts as 0) |
| **Arm Raise** | 20% | Hip–shoulder–elbow angle |
| **Shoulder Symmetry** | 15% | Vertical left–right shoulder gap ÷ torso length |

### 2. Weighted Risk Score

Each metric value $x$ is mapped piecewise-linearly between its warning threshold $w$ and critical threshold $c$, then weighted:

```math
s(x) = \begin{cases} 50 \cdot \dfrac{x}{w} & x \le w \\[6pt] 50 + 50 \cdot \min\left(\dfrac{x - w}{c - w},\ 1\right) & x > w \end{cases}, \qquad R = \sum_{m} \frac{W_m}{100} \, s_m(x_m)
```

Calibration records 5 seconds of upright sitting and sets each threshold to $\max(\text{default},\ \mu + k\sigma)$, so a personal threshold is never stricter than the default.

### 3. Time-Buffered Posture State Machine

| State | Trigger Condition | System Response |
| :--- | :--- | :--- |
| **GOOD** | $R \le 33$, or poor for less than 15 s | Green status, time counted as good posture |
| **WARNING** | $R \gt 33$ continuously for $\ge 15\text{s}$ | Amber status and a hint on the dashboard |
| **BAD** | $R \gt 33$ continuously for $\ge 30\text{s}$ | Two-tone beep, desktop notification, tab title alert |
| **CRITICAL** | $R \gt 33$ continuously for $\ge 60\text{s}$ | Three-tone beep, "time for a break" notification, stretch suggestions |
| **AWAY / Standing** | No person, or the user stands up | Timers pause and alerts reset |

```mermaid
flowchart LR
    A["Webcam / IP Camera"] --> B["OpenCV Camera Thread"]
    B --> C["MediaPipe Pose\n(best visible side)"]
    C --> D["4 Ergonomic Metrics\n+ Personal Thresholds"]
    D --> E["Weighted Risk Score\n+ Time-Buffered States"]
    E -->|MJPEG + JSON| F["FastAPI"]
    E --> G[("MongoDB or stats.json")]
    F --> H["Next.js Dashboard\nSound / Desktop Alerts"]
```

### 4. Accuracy on Labelled Side-View Data

Default thresholds were fitted on the Kaggle Side-View 3-Keypoint set with a fixed rule (warning = 90th percentile of good frames, critical = 90th percentile of poor frames), then checked on data that was not used for fitting. Frame-level results, side-on frames only:

| Dataset | Used for Fitting | n | Recall | Specificity | Cohen's κ (before → after) |
| :--- | :---: | ---: | ---: | ---: | :--- |
| Kaggle Side-View 3-Keypoint | Yes | 256 | 0.85 | 0.84 | 0.08 → 0.67 |
| Kaggle 4-Class (`leaning_backward` counted as good) | No | 409 | 0.76 | 0.96 | 0.41 → 0.73 |
| 5 Pexels clips (labelled by hand) | No* | 139 | 0.98 | 1.00 | 0.72 → 0.88 |

\* The Pexels results were seen before the risk threshold of 33 was chosen, so the 4-class set is the fully independent test.

**Known limitations:** the fitting set covers about six people in similar rooms, and the 4-class set mixes stock photos. The numbers should be confirmed on recordings from more participants before they are quoted as clinical accuracy. Shoulder symmetry is less reliable from a side view than from the front.

---

## Application Routes & Modules

| Route | Module | Key Capabilities |
| :--- | :--- | :--- |
| `/` | **Live Dashboard** | Camera feed with skeleton overlay, risk gauge, per-metric scores, camera-angle warning, 4-step setup guide |
| `/analytics` | **Analytics** | Today's score, 7 / 30-day trends, time split by posture state, daily breakdown |
| `/achievements` | **Streaks & Badges** | Current and best streak, 28-day posture calendar, 13 badges in bronze / silver / gold / platinum |
| `/exercises` | **Guided Stretches** | 9 neck, shoulder and upper-back stretches with step-by-step instructions and a built-in timer |
| `/settings` | **Settings** | Slump and forward-head thresholds, sound and desktop alerts, repeat interval, camera source, calibration |

---

## Web Interface Showcase (English UI)

Screenshots use demo data. The camera frame is drawn with the backend's own skeleton and HUD code (no real person), and the history is one month of generated days.

### 1. First-Run Setup Guide & Dark Theme (`/`)
<div align="center">
  <img src="docs/assets/en/setup-guide.png" alt="First-run setup guide warning that the camera is at an angle" width="48%" />
  <img src="docs/assets/en/dashboard-dark.png" alt="Live dashboard in the dark theme" width="48%" />
</div>

### 2. Analytics & Streaks (`/analytics` & `/achievements`)
<div align="center">
  <img src="docs/assets/en/analytics.png" alt="Analytics page" width="48%" />
  <img src="docs/assets/en/streaks.png" alt="Streaks and badges page" width="48%" />
</div>

### 3. Guided Stretches & Settings (`/exercises` & `/settings`)
<div align="center">
  <img src="docs/assets/en/exercises.png" alt="Exercises page" width="48%" />
  <img src="docs/assets/en/settings.png" alt="Settings page" width="48%" />
</div>

---

## Repository Structure

```text
Postureproject_KKBS/
├── backend/                        # FastAPI + MediaPipe Pose + OpenCV camera thread
│   ├── main.py                     # API, MJPEG stream, host/CORS guards, serves the built dashboard
│   ├── posture_engine.py           # Metrics, weighted risk score, calibration, state machines, statistics
│   ├── evaluation/                 # Accuracy evaluation (Accuracy, F1, κ, ROC AUC, Bland-Altman, PCK)
│   ├── tests/                      # pytest: engine logic and every API route (no camera needed)
│   ├── config.example.json         # Default thresholds (config.json is created on first run)
│   ├── requirements.txt            # Runtime dependencies (mediapipe 0.10.21, numpy 1.26.4)
│   └── requirements-dev.txt        # Adds pytest and httpx
├── frontend/                       # Next.js 16 + React 19 + TypeScript + Tailwind CSS v4 (static export)
│   ├── public/demo/                # Camera frames for demo mode, drawn with the backend's overlay code
│   ├── scripts/                    # Post-build fix for Next 16 prefetch files on static hosts
│   └── app/
│       ├── page.tsx                # Live dashboard
│       ├── analytics/              # Daily, weekly and monthly statistics
│       ├── achievements/           # Streaks and badges
│       ├── exercises/              # Guided stretches
│       ├── settings/               # Thresholds, alerts, camera, calibration
│       ├── components/             # Navbar, PostureAlerts, SetupGuide, shared UI, icon set
│       └── lib/                    # API client, demo mode, alerts, preferences, i18n (Thai / English)
├── docs/assets/                    # UI screenshots (en / th)
├── .github/workflows/ci.yml        # pytest, eslint, next build
├── README.md                       # English documentation
└── README.th.md                    # Thai documentation
```

---

## Quick Start

Requires **Python 3.11** and **Node.js 20+**.

### 1. Install (once)

```bash
git clone https://github.com/jirachotpi/Postureproject_KKBS.git
cd Postureproject_KKBS

python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r backend/requirements.txt

cd frontend && npm install && npm run build && cd ..
```

`npm run build` writes the dashboard to `frontend/out`, which the backend serves. Run it again after changing frontend code.

### 2. Run

```bash
cd backend
python main.py --open        # camera, API and dashboard at http://localhost:8000
```

The first time the dashboard opens, a **Get started** card walks through four steps:

1. Connect a camera (camera index or IP camera / DroidCam URL in Settings).
2. Place it beside you, 1–1.5 m away at shoulder height, so it sees your ear, shoulder and hip.
3. Press **Calibrate** and sit upright and still for 5 seconds.
4. Optional: allow desktop notifications and press **Test alert** in Settings.

Then leave the NangTrong tab open while you work. Alerts need the tab to stay open (it can be minimised or in the background); browsers play sound only after one click on the page.

### 3. Configuration

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `PORT` | `8000` | Server port |
| `HOST` | `127.0.0.1` | Listen on this machine only. `0.0.0.0` exposes the camera feed and settings to the network without a login |
| `ALLOWED_HOSTS` | – | Extra host names to accept, comma-separated |
| `CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Origins allowed to call the API (the dev server) |
| `MONGO_URI` | `mongodb://localhost:27017/` | Statistics go to the `ErgoSideDB` database, or `backend/stats.json` when MongoDB is not reachable |
| `POSTURE_DISABLE_CAMERA` | – | Set to `1` to run without opening the webcam (tests, frontend work) |
| `FRONTEND_DIR` | `frontend/out` | Folder of the built dashboard |

`mediapipe` is pinned to **0.10.21**, the last release with `mp.solutions.pose`, which needs `numpy < 2`.

### 4. Frontend Development

```bash
# Terminal 1: API at http://localhost:8000
cd backend && python main.py

# Terminal 2: hot reload at http://localhost:3000
cd frontend && npm run dev
```

### 5. Demo Mode (No Camera or Backend)

```bash
cd frontend
NEXT_PUBLIC_DEMO_MODE=true npm run dev
# Windows PowerShell: $env:NEXT_PUBLIC_DEMO_MODE="true"; npm run dev
```

The dashboard answers every API call in the browser with simulated data (`app/lib/demo.ts`). Posture slips from good to a slouch about every 80 seconds so the alerts can be seen, and a month of generated history fills Analytics and Streaks. A banner on every page says the data is simulated.

Builds on Vercel turn demo mode on by themselves: import the repository on Vercel and set **Root Directory** to `frontend`. No other settings are needed.

---

## API

| Endpoint | Purpose |
| :--- | :--- |
| `GET /video_feed` | Camera stream with skeleton overlay (MJPEG) |
| `GET /status` | Posture state, risk score, per-metric values, `camera_side_on` |
| `GET /health` | Backend, camera and storage status |
| `POST /calibrate` | Start a 5-second calibration |
| `GET /settings` · `POST /settings` | Read or change `slump_threshold` and `fhp_threshold` |
| `POST /camera` | Switch camera: an index `0–99` or an `http(s)://` / `rtsp(s)://` URL (file paths are rejected) |
| `GET /statistics` | Seconds in each state today |
| `GET /history` | Every day with ergonomic score and state breakdown |

Interactive docs: `http://localhost:8000/docs`

---

## Testing & Evaluation

```bash
cd backend
pip install -r requirements-dev.txt
pytest -q                     # engine, calibration, storage fallback, every API route, host/CORS guards

cd ../frontend
npm run lint && npm run build

cd ../backend                 # accuracy on your own labelled clips or photos
python -m evaluation.evaluate --labels eval-data/labels.csv --out eval-report
```

The evaluation reports Accuracy, Precision, Recall, Specificity, F1 and Cohen's κ with 95% confidence intervals (resampled per participant), ROC AUC per metric, and MAE / Bland-Altman / ICC when hand-measured angles are available. See [backend/evaluation/README.md](backend/evaluation/README.md) for the data format and the research behind the method.

---

## Author & Copyright

**Jirachot Pimpalia**
- GitHub: [@jirachotpi](https://github.com/jirachotpi)

Started as the KKBS team posture project. The first dashboard came from [kittanu-t/Postureproject_KKBS_frontend](https://github.com/kittanu-t/Postureproject_KKBS_frontend); it has since been merged into `frontend/` and rebuilt.

> **Copyright © 2026 Jirachot Pimpalia.** The source code is released under the [MIT License](LICENSE).
>
> Pose estimation uses Google [MediaPipe](https://github.com/google-ai-edge/mediapipe) (Apache-2.0), which keeps its own license. Threshold fitting used the [Sitting Posture Side-View 3-Keypoint](https://www.kaggle.com/datasets/keyshiftf/iot-sitting-posture-dir2-sideview-3kpt) dataset (CC BY 4.0); no dataset images are included in this repository.
