"use client";
import { useEffect, useState } from "react";

import { API_BASE, API_LABEL, apiFetch, getJson, isStatus } from "./lib/api";
import { DEMO_MODE, demoFrameSrc } from "./lib/demo";
import { useI18n, type Text } from "./lib/i18n";
import { Badge, Banner, Button, Card, CardHeader, PageHeader, ProgressBar, Spinner, StatTile, TONE, alpha } from "./components/ui";
import { IconActivity, IconAlert, IconServer, IconTarget, IconUser, IconVideo, IconVideoOff } from "./components/icons";
import SetupGuide, { guideComplete, useGuideHidden } from "./components/SetupGuide";

// ─── Types ────────────────────────────────────────────────────────────────────
interface MetricScores { head: number; spine: number; arm: number; shoulder: number; }
interface MetricStates { head: string; spine: string; arm: string; shoulder: string; }

interface Status {
  state: string;
  risk_score: number;
  metric_scores: MetricScores;
  metric_states: MetricStates;
  fhp_ratio: number;
  slump_angle: number;
  arm_raise_angle: number;
  arm_elbow_angle: number;
  shoulder_sym: number;
  is_calibrated: boolean;
  is_calibrating?: boolean;
  is_standing: boolean;
  camera_online?: boolean;
  /** false when the shoulders are far apart horizontally: the camera sees the user at an angle */
  camera_side_on?: boolean;
}

// ─── Palette ──────────────────────────────────────────────────────────────────
const STATE_CONFIG: Record<string, { color: string; label: Text; hint: Text }> = {
  GOOD: {
    color: TONE.good, label: { en: "Good", th: "ท่าดี" },
    hint: { en: "Posture is within your calibrated range.", th: "ท่านั่งอยู่ในเกณฑ์ที่ปรับไว้สำหรับคุณ" },
  },
  WARNING: {
    color: TONE.warn, label: { en: "Warning", th: "เริ่มผิดท่า" },
    hint: { en: "Minor deviation detected. Adjust soon.", th: "ท่านั่งเริ่มเบี่ยงเล็กน้อย ปรับท่าสักหน่อย" },
  },
  BAD: {
    color: TONE.bad, label: { en: "Bad", th: "ผิดท่า" },
    hint: { en: "Prolonged poor posture. Please correct it.", th: "นั่งผิดท่ามานาน ควรปรับท่าตอนนี้" },
  },
  CRITICAL: {
    color: TONE.crit, label: { en: "Critical", th: "ผิดท่ามาก" },
    hint: { en: "Extended poor posture. Take a break now.", th: "นั่งผิดท่านานเกินไป ลุกพักสักครู่" },
  },
  AWAY: {
    color: TONE.away, label: { en: "Away", th: "ไม่อยู่" },
    hint: { en: "Standing or away from the desk.", th: "ยืนอยู่ หรือไม่ได้นั่งที่โต๊ะ" },
  },
  NO_PERSON: {
    color: TONE.idle, label: { en: "No person", th: "ไม่พบคน" },
    hint: { en: "No one in view. Sit side-on to the camera.", th: "ไม่เห็นใครในภาพ นั่งหันด้านข้างให้กล้อง" },
  },
  TRACKING: {
    color: TONE.idle, label: { en: "Tracking", th: "กำลังค้นหา" },
    hint: { en: "Looking for ear, shoulder and hip…", th: "กำลังหาหู ไหล่ และสะโพก…" },
  },
  NO_CAMERA: {
    color: TONE.warn, label: { en: "No camera", th: "ไม่มีกล้อง" },
    hint: { en: "No frames from the camera. Check the source in Settings.", th: "ไม่ได้รับภาพจากกล้อง ตรวจแหล่งกล้องในหน้าตั้งค่า" },
  },
  OFFLINE: {
    color: TONE.idle, label: { en: "Offline", th: "ออฟไลน์" },
    hint: { en: "The backend is not running.", th: "backend ไม่ได้ทำงาน" },
  },
};

const METRIC_LABEL: Record<string, Text> = {
  head: { en: "Head (FHP)", th: "ศีรษะ (คอยื่น)" },
  spine: { en: "Spine (slump)", th: "หลัง (หลังค่อม)" },
  arm: { en: "Arm raise", th: "การยกแขน" },
  shoulder: { en: "Shoulders", th: "ไหล่" },
};

function riskBand(score: number): { color: string; label: Text } {
  if (score <= 33) return { color: TONE.good, label: { en: "Low risk", th: "ความเสี่ยงต่ำ" } }; // engine RISK_THRESHOLD
  if (score < 50) return { color: TONE.warn, label: { en: "Moderate", th: "ปานกลาง" } };
  if (score < 75) return { color: TONE.bad, label: { en: "High", th: "สูง" } };
  return { color: TONE.crit, label: { en: "Critical", th: "สูงมาก" } };
}

// ─── Risk Score Gauge ─────────────────────────────────────────────────────────
function RiskGauge({ score }: { score: number }) {
  const { t, pick } = useI18n();
  const s = Math.max(0, Math.min(100, score));
  const arc = "M14 78 A66 66 0 0 1 146 78";
  const len = Math.PI * 66;
  const filled = (s / 100) * len;
  const band = riskBand(s);

  return (
    <div className="flex flex-col items-center">
      <svg viewBox="0 0 160 92" className="w-full max-w-[220px]" role="img"
        aria-label={t(`Risk score ${Math.round(s)} out of 100, ${pick(band.label)}`, `คะแนนความเสี่ยง ${Math.round(s)} จาก 100 ${pick(band.label)}`)}>
        <path d={arc} fill="none" stroke={TONE.grid} strokeWidth={12} strokeLinecap="round" />
        <path d={arc} fill="none" stroke={band.color} strokeWidth={12} strokeLinecap="round"
          strokeDasharray={`${filled} ${len}`} strokeOpacity={filled < 1 ? 0 : 1}
          style={{ transition: "stroke-dasharray 500ms ease-out, stroke 300ms" }} />
        <text x={80} y={66} textAnchor="middle" fill={TONE.fg} fontSize={32} fontWeight={600}
          style={{ fontFamily: "var(--font-mono)" }}>{Math.round(s)}</text>
        <text x={80} y={84} textAnchor="middle" fill={TONE.idle} fontSize={9} letterSpacing={1.5}>{t("RISK / 100", "ความเสี่ยง / 100")}</text>
      </svg>
      <span className="mt-1 text-sm font-medium" style={{ color: band.color }}>{pick(band.label)}</span>
    </div>
  );
}

// ─── Per-Metric Row ───────────────────────────────────────────────────────────
function MetricRow({ metric, score, stateKey }: { metric: string; score: number; stateKey: string }) {
  const { t, pick } = useI18n();
  const cfg = STATE_CONFIG[stateKey] ?? STATE_CONFIG.OFFLINE;
  const label = METRIC_LABEL[metric] ? pick(METRIC_LABEL[metric]) : metric;
  return (
    <div>
      <div className="mb-1.5 flex items-center justify-between gap-2">
        <span className="truncate text-xs text-muted">{label}</span>
        <span className="flex items-center gap-2">
          <span className="font-mono text-xs text-subtle tabular-nums">{Math.round(score)}</span>
          <Badge color={cfg.color}>{pick(cfg.label)}</Badge>
        </span>
      </div>
      <ProgressBar value={score} color={cfg.color} label={t(`${label} risk`, `ความเสี่ยงของ${label}`)} />
    </div>
  );
}

function SystemRow({ icon, label, value, color }: { icon: React.ReactNode; label: string; value: string; color: string }) {
  return (
    <div className="flex items-center justify-between gap-3 py-3 first:pt-0 last:pb-0">
      <span className="flex items-center gap-2.5 text-sm text-muted">
        <span className="text-subtle">{icon}</span>{label}
      </span>
      <Badge color={color} dot>{value}</Badge>
    </div>
  );
}

// ─── Main Dashboard ───────────────────────────────────────────────────────────
export default function PostureDashboard() {
  const { t, pick } = useI18n();
  const [status, setStatus] = useState<Status | null>(null);
  const [calibRequested, setCalibRequested] = useState(false);
  const [backendOnline, setBackendOnline] = useState(false);
  const [guideHidden, setGuideHidden] = useGuideHidden();

  useEffect(() => {
    const interval = setInterval(async () => {
      try {
        const data = await getJson<Status>("/status", isStatus);
        setStatus(data);
        setBackendOnline(true);
      } catch {
        setBackendOnline(false);
        setStatus(null);
      }
    }, 1000);
    return () => clearInterval(interval);
  }, []);

  // Trust the backend's is_calibrating flag; the local flag only covers the request round-trip
  const calibrating = calibRequested || !!status?.is_calibrating;

  const handleCalibrate = async () => {
    if (calibrating) return;
    setCalibRequested(true);
    try { await apiFetch("/calibrate", { method: "POST" }); } catch { /* offline */ }
    setTimeout(() => setCalibRequested(false), 1500);
  };

  // The engine keeps its last state when frames stop, so a dead camera must not read as "Good"
  const stateKey = !status ? "OFFLINE" : status.camera_online === false ? "NO_CAMERA" : status.state;
  const cfg = STATE_CONFIG[stateKey] ?? STATE_CONFIG.OFFLINE;
  const riskScore = status?.risk_score ?? 0;
  const mScores = status?.metric_scores ?? { head: 0, spine: 0, arm: 0, shoulder: 0 };
  const mStates = status?.metric_states ?? { head: "GOOD", spine: "GOOD", arm: "GOOD", shoulder: "GOOD" };
  const live = backendOnline && status?.camera_online !== false;
  const showGuide = backendOnline && !!status && !guideHidden && !guideComplete(status);

  return (
    <>
      <PageHeader
        title={t("Dashboard", "แดชบอร์ด")}
        description={t("Real-time sitting posture from a side-view camera, scored by the weighted risk engine.",
          "ท่านั่งแบบเรียลไทม์จากกล้องด้านข้าง ให้คะแนนด้วยระบบประเมินความเสี่ยงแบบถ่วงน้ำหนัก")}
        actions={
          <Button onClick={handleCalibrate} disabled={calibrating || !backendOnline}>
            {calibrating ? <Spinner /> : <IconTarget />}
            {calibrating ? t("Calibrating…", "กำลังปรับเทียบ…") : t("Calibrate", "ปรับเทียบ")}
          </Button>
        }
      />

      {showGuide && status && (
        <SetupGuide status={status} calibrating={calibrating} onCalibrate={handleCalibrate} onHide={() => setGuideHidden(true)} />
      )}
      {!showGuide && backendOnline && status && !status.is_calibrated && !calibrating && (
        <Banner color={TONE.warn} icon={<IconTarget className="h-5 w-5" />} title={t("Calibration recommended", "ควรปรับเทียบก่อนใช้งาน")}
          action={
            <div className="flex flex-wrap gap-2">
              <Button variant="secondary" size="sm" onClick={() => setGuideHidden(false)}>{t("Show setup guide", "ดูขั้นตอนเริ่มต้น")}</Button>
              <Button variant="secondary" size="sm" onClick={handleCalibrate}>{t("Run calibration", "ปรับเทียบเลย")}</Button>
            </div>
          }>
          {t("Sit upright, side-on to the camera, for 5 seconds. Thresholds are then fitted to your body instead of the defaults.",
            "นั่งหลังตรง หันด้านข้างให้กล้อง 5 วินาที ระบบจะตั้งเกณฑ์ให้เข้ากับร่างกายของคุณแทนค่าเริ่มต้น")}
        </Banner>
      )}
      {live && status?.camera_side_on === false && status.state !== "NO_PERSON" && status.state !== "AWAY" && (
        <Banner color={TONE.warn} icon={<IconVideo className="h-5 w-5" />} title={t("Camera is at an angle", "กล้องมองเฉียง")}>
          {t("The camera should see you exactly from the side, about 1–1.5 m away at shoulder height. Turn the camera or your chair: from an angle, slump and forward-head readings are not reliable",
            "กล้องควรมองเห็นคุณจากด้านข้างตรงๆ ห่างประมาณ 1–1.5 เมตร สูงระดับไหล่ ให้หมุนกล้องหรือเก้าอี้ เพราะถ้ามองเฉียง ค่าหลังค่อมและคอยื่นจะไม่แม่นยำ")}
          {calibrating ? t(", and this calibration will be off.", " และการปรับเทียบครั้งนี้จะคลาดเคลื่อน") : t(".", "")}
        </Banner>
      )}
      {calibrating && (
        <Banner color={TONE.accent} icon={<Spinner className="h-4 w-4" />} title={t("Calibrating…", "กำลังปรับเทียบ…")}>
          {t("Hold your best upright posture and stay still until this message disappears.",
            "นั่งหลังตรงในท่าที่ดีที่สุด และนิ่งไว้จนกว่าข้อความนี้จะหายไป")}
        </Banner>
      )}

      <div className="grid gap-5 lg:grid-cols-12">
        {/* ── Left: camera + raw metrics ── */}
        <div className="space-y-5 lg:col-span-8">
          <Card className="overflow-hidden">
            <div className="border-b border-line px-5 py-4">
              <CardHeader
                icon={<IconVideo />}
                title={t("Camera feed", "ภาพจากกล้อง")}
                description={t("MediaPipe Pose · side view", "MediaPipe Pose · มุมด้านข้าง")}
                action={live
                  ? <Badge color={TONE.accent} dot pulse>{t("Live", "สด")}</Badge>
                  : <Badge>{backendOnline ? t("No signal", "ไม่มีสัญญาณ") : t("Offline", "ออฟไลน์")}</Badge>}
              />
            </div>
            <div className={`relative aspect-video ${live ? "bg-black" : "bg-surface-2"}`}>
              {live ? (
                <>
                  {/* MJPEG stream from the backend: next/image cannot render it */}
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={DEMO_MODE ? demoFrameSrc(status?.state) : `${API_BASE}/video_feed`}
                    alt={t("Live posture camera feed with skeleton overlay", "ภาพสดจากกล้องพร้อมโครงร่างท่าทาง")}
                    className="absolute inset-0 h-full w-full object-contain" />
                  <div className="absolute left-3 top-3">
                    <Badge color={cfg.color} dot solid>{pick(cfg.label)}</Badge>
                  </div>
                </>
              ) : (
                <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 px-6 text-center">
                  <IconVideoOff className="mb-1 h-6 w-6 text-subtle" />
                  <p className="text-sm font-medium text-muted">{t("Camera feed unavailable", "ไม่มีภาพจากกล้อง")}</p>
                  <p className="max-w-sm text-xs text-subtle">
                    {backendOnline
                      ? t("No camera signal. Check the camera source in Settings.", "ไม่มีสัญญาณจากกล้อง ตรวจแหล่งกล้องในหน้าตั้งค่า")
                      : <>{t("Start the backend at", "เปิด backend ที่")} <code className="font-mono text-muted">{API_LABEL}</code></>}
                  </p>
                </div>
              )}
            </div>
          </Card>

          <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
            <StatTile label={t("FHP ratio", "คอยื่น (FHP)")} value={((status?.fhp_ratio ?? 0) * 100).toFixed(1)} unit="%"
              hint={t("Ear ahead of shoulder", "หูยื่นเลยไหล่")} icon={<IconActivity />} color={TONE.info} />
            <StatTile label={t("Slump", "หลังค่อม")} value={(status?.slump_angle ?? 0).toFixed(1)} unit="°"
              hint={t("Forward lean (reclining = 0)", "เอนไปข้างหน้า (เอนพิงพนัก = 0)")} icon={<IconActivity />} color={TONE.away} />
            <StatTile label={t("Arm raise", "ยกแขน")} value={(status?.arm_raise_angle ?? 0).toFixed(1)} unit="°"
              hint={t("Upper arm from torso", "มุมต้นแขนกับลำตัว")} icon={<IconActivity />} color={TONE.bad} />
            <StatTile label={t("Shoulder sym.", "ไหล่เอียง")} value={((status?.shoulder_sym ?? 0) * 100).toFixed(1)} unit="%"
              hint={t("Left / right height gap", "ความสูงไหล่ซ้าย/ขวาต่างกัน")} icon={<IconActivity />} color={TONE.accent} />
          </div>
        </div>

        {/* ── Right: state, risk, system ── */}
        <div className="space-y-5 lg:col-span-4">
          <Card className="p-5">
            <p className="text-xs font-medium text-muted">{t("Current posture", "ท่านั่งตอนนี้")}</p>
            <div className="mt-2 flex items-center gap-3" aria-live="polite">
              <span className="h-3 w-3 shrink-0 rounded-full transition-colors"
                style={{ background: cfg.color, boxShadow: `0 0 0 4px ${alpha(cfg.color, 15)}` }} aria-hidden="true" />
              <p className="text-3xl font-semibold tracking-tight transition-colors" style={{ color: cfg.color }}>{pick(cfg.label)}</p>
            </div>
            <p className="mt-2 text-sm text-muted">{pick(cfg.hint)}</p>

            <div className="my-5 h-px bg-line" />

            <p className="text-xs font-medium text-muted">{t("Weighted risk score", "คะแนนความเสี่ยงแบบถ่วงน้ำหนัก")}</p>
            <div className="mt-3 flex justify-center">
              <RiskGauge score={riskScore} />
            </div>

            <div className="mt-5 space-y-4">
              {(["head", "spine", "arm", "shoulder"] as const).map((k) => (
                <MetricRow key={k} metric={k} score={mScores[k]} stateKey={mStates[k]} />
              ))}
            </div>
          </Card>

          <Card className="p-5">
            <p className="mb-4 text-xs font-medium text-muted">{t("System", "ระบบ")}</p>
            <div className="divide-y divide-line">
              <SystemRow icon={<IconTarget />} label={t("Calibration", "การปรับเทียบ")}
                value={!status ? "—" : status.is_calibrated ? t("Personalised", "ปรับให้คุณแล้ว") : t("Required", "ยังไม่ได้ทำ")}
                color={!status ? TONE.idle : status.is_calibrated ? TONE.good : TONE.warn} />
              <SystemRow icon={<IconUser />} label={t("Presence", "ผู้ใช้")}
                value={status?.is_standing ? t("Away", "ไม่อยู่") : status ? t("Sitting", "นั่งอยู่") : "—"}
                color={status?.is_standing ? TONE.away : status ? TONE.info : TONE.idle} />
              <SystemRow icon={<IconServer />} label="Backend"
                value={backendOnline ? t("Online", "ออนไลน์") : t("Offline", "ออฟไลน์")}
                color={backendOnline ? TONE.good : TONE.idle} />
            </div>
          </Card>

          {!backendOnline && (
            <div className="flex items-start gap-3 rounded-xl border border-line bg-surface px-4 py-3 text-xs text-muted">
              <IconAlert className="mt-0.5 h-4 w-4 shrink-0 text-warn" />
              <span>
                {t("Live values stay at zero until the backend responds on", "ค่าต่างๆ จะเป็นศูนย์จนกว่า backend จะตอบที่")}{" "}
                <code className="font-mono">{API_LABEL}</code>
              </span>
            </div>
          )}
        </div>
      </div>
    </>
  );
}
