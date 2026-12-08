# 🤖 AI Posture Detection

โปรแกรมตรวจจับท่านั่งผิดวิธีจากกล้องด้านข้าง เพื่อป้องกันอาการ Office Syndrome
แจ้งเตือนเมื่อ **คอยื่น (Text Neck)**, **หลังค่อม (Hunchback)** หรือ **นั่งนานเกินไป**

## 📂 ไฟล์ในโปรเจกต์
- `posture_engine.py`: ตัวประมวลผลท่าทาง ใช้ **MediaPipe Pose** หาจุดข้อต่อ แล้วคำนวณมุมคอ/หลัง พร้อมระบบ Calibrate ที่ปรับเกณฑ์ตามท่านั่งปกติของผู้ใช้แต่ละคน และบันทึกสถิติลง MongoDB
- `main.py`: API เซิร์ฟเวอร์ (FastAPI) ที่เปิดกล้องและส่งผลให้หน้าเว็บ
- `requirements.txt`: Library ที่ต้องติดตั้ง

หน้าเว็บ (Frontend) อยู่ที่ repo [Postureproject_KKBS_frontend](https://github.com/kittanu-t/Postureproject_KKBS_frontend)

## 🛠️ วิธีติดตั้ง (Installation)

1. **Clone โปรเจกต์นี้** หรือดาวน์โหลดเป็น ZIP แล้วแตกไฟล์
2. **ติดตั้ง Library** ผ่าน Terminal:
   ```bash
   pip install -r requirements.txt
   ```
3. **เปิด MongoDB** ที่ `mongodb://localhost:27017/` (ใช้เก็บสถิติท่านั่งในฐานข้อมูล `ErgoSideDB`)

## ▶️ วิธีใช้งาน

```bash
python main.py
```

เซิร์ฟเวอร์จะเปิดที่ `http://localhost:8000` และใช้กล้องตัวที่ `0` เป็นค่าเริ่มต้น (เปลี่ยนได้ผ่าน `POST /camera`)

| Endpoint | หน้าที่ |
| :--- | :--- |
| `GET /video_feed` | ภาพจากกล้องพร้อมโครงร่างท่าทาง (MJPEG) |
| `GET /status` | สถานะท่านั่งล่าสุด |
| `POST /calibrate` | เริ่ม Calibrate ท่านั่งปกติของผู้ใช้ |
| `GET /settings`, `POST /settings` | ดูและปรับเกณฑ์แจ้งเตือน |
| `POST /camera` | เปลี่ยนกล้อง (เลขกล้องหรือ URL) |
| `GET /statistics`, `GET /history` | สถิติและประวัติท่านั่ง |

ค่าที่ตั้งไว้และผล Calibrate จะถูกบันทึกในไฟล์ `config.json`
