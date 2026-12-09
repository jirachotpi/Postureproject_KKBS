# วัดความแม่นยำของระบบตรวจท่านั่ง

เครื่องมือนี้วัดว่าระบบตัดสิน "ท่าดี / ท่าไม่ดี" ตรงกับคำตัดสินของคนมากแค่ไหน และถ้ามีมุมที่วัดด้วยมือ
(เช่นจาก Kinovea) จะวัดว่ามุมที่ระบบคำนวณคลาดเคลื่อนกี่องศา โดยใช้สูตรเดียวกับระบบที่รันจริง
(`posture_engine.compute_posture_metrics` และ `RiskScoreCalculator`)

```bash
cd backend
python -m evaluation.evaluate --labels eval-data/labels.csv --out eval-report
```

ผลลัพธ์อยู่ใน `eval-report/`: `report.md` (สรุป), `report.json` (ตัวเลขทั้งหมด), `predictions.csv` (ผลรายเฟรมไว้ดูว่าผิดตรงไหน)

ตัวเลือก
- `--model-complexity 0|1|2` เทียบโมเดล MediaPipe lite / full (ค่าที่ใช้จริง) / heavy
- `--video-step 0.5` เก็บเฟรมจากวิดีโอทุก 0.5 วินาที
- `--config config.json` ใช้เกณฑ์ที่ได้จากการ Calibrate แทนค่าเริ่มต้น (ใช้เมื่อทดสอบกับคนที่ Calibrate คนเดียว)

## รูปแบบ `labels.csv`

```csv
path,label,subject,start_s,end_s,cva_deg,trunk_deg
p01/upright.jpg,good,p01,,,56.0,2.5
p01/session.mp4,good,p01,0,30,,
p01/session.mp4,forward_head,p01,30,60,,
p01/session.mp4,slouch,p01,60,90,,
```

| คอลัมน์ | จำเป็น | ความหมาย |
| :-- | :-- | :-- |
| `path` | ✓ | รูปหรือวิดีโอ (path เทียบกับไฟล์ csv) |
| `label` | ✓ | `good` (หรือ upright / neutral / correct / 0) ถ้าเป็นชื่ออื่นถือว่าเป็นท่าไม่ดี เช่น `forward_head`, `slouch`, `lean_forward`, `arm_raised` |
| `subject` | แนะนำ | รหัสผู้เข้าร่วม ช่วงความเชื่อมั่น 95% จะสุ่มทีละคนแทนทีละเฟรม เพราะเฟรมของคนเดียวกันไม่เป็นอิสระต่อกัน |
| `start_s`, `end_s` | – | ช่วงเวลาในวิดีโอที่ติดป้ายนี้ |
| `cva_deg`, `trunk_deg` | – | มุมที่วัดด้วยมือ ใช้คำนวณ MAE, Bland-Altman, ICC |

เก็บข้อมูลไว้ใน `backend/eval-data/` ซึ่งอยู่ใน `.gitignore` แล้ว ภาพและวิดีโอของผู้เข้าร่วมเป็นข้อมูลส่วนบุคคล อย่า commit ขึ้น GitHub

## วิธีเก็บข้อมูลทดสอบ

1. **กล้อง** วางด้านข้างตั้งฉากกับลำตัว (90°) ห่าง 1–1.5 ม. สูงระดับไหล่ เห็นหู ไหล่ และสะโพกครบ
   งานวิจัยพบว่ามุมกล้องด้านข้างให้มุมในระนาบ sagittal แม่นที่สุด ถ้ากล้องเฉียง มุมจะเพี้ยน
2. **ผู้เข้าร่วม** อย่างน้อย 10 คน (ยิ่งหลากหลายรูปร่าง เสื้อผ้า เก้าอี้ แสง ยิ่งดี) ขอความยินยอมเป็นลายลักษณ์อักษรก่อนถ่าย
3. **ท่าที่ให้ทำ** ครั้งละ 30–60 วินาที: นั่งตรง (`good`), คอยื่น (`forward_head`), หลังค่อม (`slouch`),
   เอนไปหน้า (`lean_forward`), ยกแขนสูง (`arm_raised`) และท่าทำงานปกติ ซึ่งให้คนติดป้ายเอง
4. **ติดป้าย** ให้ผู้ประเมิน 2 คน (ถ้ามีนักกายภาพยิ่งดี) ติดป้ายแยกกันโดยไม่เห็นผลของระบบ แล้วใช้เฉพาะช่วงที่ตรงกัน
5. **มุมอ้างอิง (ถ้าทำได้)** ติดสติกเกอร์ที่ C7 และ tragus ถ่ายภาพนิ่ง แล้ววัด CVA ใน Kinovea
   เพื่อเทียบกับค่า `cva` ของระบบ ซึ่งใช้ไหล่แทน C7
6. **แยกข้อมูล** ถ้าจะปรับเกณฑ์ (threshold) จากผลนี้ ให้แบ่งผู้เข้าร่วมเป็นชุดปรับเกณฑ์กับชุดทดสอบ
   ห้ามคนเดียวกันอยู่ทั้งสองชุด ไม่อย่างนั้นตัวเลขความแม่นยำจะสูงเกินจริง

## อ่านผลอย่างไร

| ตัวชี้วัด | ความหมาย |
| :-- | :-- |
| Detection rate | สัดส่วนเฟรมที่ MediaPipe หา หู ไหล่ สะโพก เจอ (เฟรมที่หาไม่เจอไม่นับในความแม่นยำ แต่รายงานแยก) |
| Accuracy / F1 / κ | ความถูกต้องของคำตัดสิน "ท่าไม่ดี" รายเฟรม κ (Cohen's kappa) หักส่วนที่ถูกโดยบังเอิญแล้ว |
| Recall (Sensitivity) | ท่าไม่ดีจริง ระบบจับได้กี่ % ถ้าต่ำแปลว่าระบบปล่อยผ่าน |
| Specificity | ท่าดีจริง ระบบไม่เตือนผิดกี่ % ถ้าต่ำแปลว่าเตือนบ่อยจนน่ารำคาญ |
| ROC AUC รายตัวชี้วัด | ตัวชี้วัดแต่ละตัวแยกท่าดีกับไม่ดีได้ดีแค่ไหน (0.5 = เดาสุ่ม, 1.0 = แยกได้หมด) ใช้เทียบว่า `fhp_ratio` หรือ `cva` ดีกว่ากัน |
| Best threshold (Youden) | เกณฑ์ที่ทำให้ Recall + Specificity สูงสุดในข้อมูลชุดนี้ ใช้เป็นจุดตั้งต้นในการปรับเกณฑ์ |
| MAE / Bland-Altman / ICC | ความคลาดเคลื่อนของมุมเทียบกับการวัดด้วยมือ งานวิจัยถือว่า ICC > 0.75 ดี และ > 0.9 ดีมาก |

ข้อจำกัด: ผลเป็นแบบรายเฟรม ส่วนระบบจริงต้องเห็นท่าไม่ดีต่อเนื่อง 15/30/60 วินาทีก่อนเตือน
จึงเตือนผิดน้อยกว่าตัวเลข Specificity ที่ได้

## งานวิจัยที่ใช้อ้างอิง

| หัวข้อ | สิ่งที่พบ | แหล่ง |
| :-- | :-- | :-- |
| มาตรฐานวัดคอยื่น | ทางคลินิกใช้ Craniovertebral angle (CVA, มุมเส้น C7–tragus กับแนวราบ) ต่ำกว่าราว 48–50° ถือว่าคอยื่น | [Psychometric properties of a mobile app to measure CVA (IJERPH 2020)](https://www.mdpi.com/1660-4601/17/18/6521) |
| วัด CVA จากวิดีโอ | AutoMCA วัด CVA จากกล้องด้านข้าง r = 0.997 เทียบกับ Kinovea แต่ใช้ marker สีติดที่ C7/tragus ส่วน MediaPipe ใช้แค่หาด้านและครอปภาพ | [AutoMCA (Automation 2025)](https://doi.org/10.3390/automation6040088) |
| ความแม่นของ MediaPipe | มุมลำตัวจาก BlazePose คลาดเคลื่อนเฉลี่ยราว 5° ส่วนมุมคอเห็นตรงกับระบบอ้างอิงแค่ปานกลาง (ICC 0.56–0.66) และมุมศีรษะมี systematic error | [Computer vision RULA vs IMU (2026)](https://journals.sagepub.com/doi/10.1177/10711813261485913), [Multi-view markerless validation](https://pmc.ncbi.nlm.nih.gov/articles/PMC13378133/), [MediaPipe Pose for postural assessment](https://www.researchgate.net/publication/398607117_A_Deep_Dive_into_MediaPipe_Pose_for_Postural_Assessment_A_Comparative_Investigation) |
| มุมกล้อง | กล้องด้านข้าง 90° ให้มุมระนาบ sagittal แม่นที่สุด ส่วนการวัดความสมมาตรซ้าย-ขวาต้องใช้กล้องด้านหน้า | [Camera viewing angle and OpenPose validity (Sensors 2025)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11819822/), [Optimal camera views for gait (arXiv 2025)](https://arxiv.org/html/2509.17805v1) |
| ระบบคล้ายกัน | ALIGN ใช้ MediaPipe ด้านข้าง (หู ไหล่ สะโพก) ได้ accuracy 97–99% แต่ป้ายมาจากกฎมุมเดียวกับที่ใช้ทำนาย จึงไม่ใช่ความแม่นยำเทียบคนประเมิน | [ALIGN (Algorithms 2026)](https://doi.org/10.3390/a19010048) |
| ชุดข้อมูลสาธารณะ | MultiPosture: keypoint จาก MediaPipe Heavy 4,800 เฟรม 13 คน ป้ายลำตัว 5 แบบ (ตรง/เอนหน้า/หลัง/ซ้าย/ขวา) ไม่มีภาพ ไม่ระบุมุมกล้อง CC BY 4.0 | [Zenodo 14230872](https://zenodo.org/records/14230872), [IEEE Access 2024](https://doi.org/10.1109/ACCESS.2024.3510034) |
