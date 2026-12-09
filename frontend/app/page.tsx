"use client";
import { useEffect, useState } from "react";

import { API_BASE, API_LABEL, getJson, isStatus } from "./lib/api";
import { Badge, Banner, Button, Card, CardHeader, PageHeader, ProgressBar, Spinner, StatTile, TONE, alpha } from "./components/ui";
import { IconActivity, IconAlert, IconServer, IconTarget, IconUser, IconVideo, IconVideoOff } from "./components/icons";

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
const STATE_CONFIG: Record<string, { color: string; label: string; hint: string }> = {
  GOOD: { color: TONE.good, label: "Good", hint: "Posture is within your calibrated range." },
  WARNING: { color: TONE.warn, label: "Warning", hint: "Minor deviation detected. Adjust soon." },
  BAD: { color: TONE.bad, label: "Bad", hint: "Prolonged poor posture. Please correct it." },
  CRITICAL: { color: TONE.crit, label: "Critical", hint: "Extended poor posture. Take a break now." },
  AWAY: { color: TONE.away, label: "Away", hint: "Standing or away from the desk." },
  NO_PERSON: { color: TONE.idle, label: "No person", hint: "No one in view. Sit side-on to the camera." },
  TRACKING: { color: TONE.idle, label: "Tracking", hint: "Looking for ear, shoulder and hip…" },
  NO_CAMERA: { color: TONE.warn, label: "No camera", hint: "No frames from the camera. Check the source in Settings." },
  OFFLINE: { color: TONE.idle, label: "Offline", hint: "The backend is not running." },
};

const METRIC_LABEL: Record<string, string> = {
  head: "Head (FHP)", spine: "Spine (slump)", arm: "Arm raise", shoulder: "Shoulders",
};

function riskBand(score: number) {
  if (score <= 33) return { color: TONE.good, label: "Low risk" }; // engine RISK_THRESHOLD
  if (score < 50) return { color: TONE.warn, label: "Moderate" };
  if (score < 75) return { color: TONE.bad, label: "High" };
  return { color: TONE.crit, label: "Critical" };
}

// ─── Risk Score Gauge ─────────────────────────────────────────────────────────
function RiskGauge({ score }: { score: number }) {
  const s = Math.max(0, Math.min(100, score));
  const arc = "M14 78 A66 66 0 0 1 146 78";
  const len = Math.PI * 66;
  const filled = (s / 100) * len;
  const band = riskBand(s);

  return (
    <div className="flex flex-col items-center">
      <svg viewBox="0 0 160 92" className="w-full max-w-[220px]" role="img"
        aria-label={`Risk score ${Math.round(s)} out of 100, ${band.label}`}>
        <path d={arc} fill="none" stroke={TONE.grid} strokeWidth={12} strokeLinecap="round" />
        <path d={arc} fill="none" stroke={band.color} strokeWidth={12} strokeLinecap="round"
          strokeDasharray={`${filled} ${len}`} strokeOpacity={filled < 1 ? 0 : 1}
          style={{ transition: "stroke-dasharray 500ms ease-out, stroke 300ms" }} />
        <text x={80} y={66} textAnchor="middle" fill={TONE.fg} fontSize={32} fontWeight={600}
          style={{ fontFamily: "var(--font-mono)" }}>{Math.round(s)}</text>
        <text x={80} y={84} textAnchor="middle" fill={TONE.idle} fontSize={9} letterSpacing={1.5}>RISK / 100</text>
      </svg>
      <span className="mt-1 text-sm font-medium" style={{ color: band.color }}>{band.label}</span>
    </div>
  );
}

// ─── Per-Metric Row ───────────────────────────────────────────────────────────
function MetricRow({ metric, score, stateKey }: { metric: string; score: number; stateKey: string }) {
  const cfg = STATE_CONFIG[stateKey] ?? STATE_CONFIG.OFFLINE;
  return (
    <div>
      <div className="mb-1.5 flex items-center justify-between gap-2">
        <span className="truncate text-xs text-muted">{METRIC_LABEL[metric] ?? metric}</span>
        <span className="flex items-center gap-2">
          <span className="font-mono text-xs text-subtle tabular-nums">{Math.round(score)}</span>
          <Badge color={cfg.color}>{cfg.label}</Badge>
        </span>
      </div>
      <ProgressBar value={score} color={cfg.color} label={`${METRIC_LABEL[metric] ?? metric} risk`} />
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
  const [status, setStatus] = useState<Status | null>(null);
  const [calibRequested, setCalibRequested] = useState(false);
  const [backendOnline, setBackendOnline] = useState(false);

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
    try { await fetch(`${API_BASE}/calibrate`, { method: "POST" }); } catch { /* offline */ }
    setTimeout(() => setCalibRequested(false), 1500);
  };

  // The engine keeps its last state when frames stop, so a dead camera must not read as "Good"
  const stateKey = !status ? "OFFLINE" : status.camera_online === false ? "NO_CAMERA" : status.state;
  const cfg = STATE_CONFIG[stateKey] ?? STATE_CONFIG.OFFLINE;
  const riskScore = status?.risk_score ?? 0;
  const mScores = status?.metric_scores ?? { head: 0, spine: 0, arm: 0, shoulder: 0 };
  const mStates = status?.metric_states ?? { head: "GOOD", spine: "GOOD", arm: "GOOD", shoulder: "GOOD" };
  const live = backendOnline && status?.camera_online !== false;

  return (
    <>
      <PageHeader
        title="Dashboard"
        description="Real-time sitting posture from a side-view camera, scored by the weighted risk engine."
        actions={
          <Button onClick={handleCalibrate} disabled={calibrating || !backendOnline}>
            {calibrating ? <Spinner /> : <IconTarget />}
            {calibrating ? "Calibrating…" : "Calibrate"}
          </Button>
        }
      />

      {backendOnline && status && !status.is_calibrated && !calibrating && (
        <Banner color={TONE.warn} icon={<IconTarget className="h-5 w-5" />} title="Calibration recommended"
          action={<Button variant="secondary" size="sm" onClick={handleCalibrate}>Run calibration</Button>}>
          Sit upright, side-on to the camera, for 5 seconds. Thresholds are then fitted to your body instead of the defaults.
        </Banner>
      )}
      {live && status?.camera_side_on === false && status.state !== "NO_PERSON" && status.state !== "AWAY" && (
        <Banner color={TONE.warn} icon={<IconVideo className="h-5 w-5" />} title="Camera is at an angle">
          The camera should see you exactly from the side, about 1–1.5 m away at shoulder height.
          Turn the camera or your chair: from an angle, slump and forward-head readings are not reliable
          {calibrating ? ", and this calibration will be off" : ""}.
        </Banner>
      )}
      {calibrating && (
        <Banner color={TONE.accent} icon={<Spinner className="h-4 w-4" />} title="Calibrating…">
          Hold your best upright posture and stay still until this message disappears.
        </Banner>
      )}

      <div className="grid gap-5 lg:grid-cols-12">
        {/* ── Left: camera + raw metrics ── */}
        <div className="space-y-5 lg:col-span-8">
          <Card className="overflow-hidden">
            <div className="border-b border-line px-5 py-4">
              <CardHeader
                icon={<IconVideo />}
                title="Camera feed"
                description="MediaPipe Pose · side view"
                action={live
                  ? <Badge color={TONE.accent} dot pulse>Live</Badge>
                  : <Badge>{backendOnline ? "No signal" : "Offline"}</Badge>}
              />
            </div>
            <div className={`relative aspect-video ${live ? "bg-black" : "bg-surface-2"}`}>
              {live ? (
                <>
                  {/* MJPEG stream from the backend: next/image cannot render it */}
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={`${API_BASE}/video_feed`} alt="Live posture camera feed with skeleton overlay"
                    className="absolute inset-0 h-full w-full object-contain" />
                  <div className="absolute left-3 top-3">
                    <Badge color={cfg.color} dot solid>{cfg.label}</Badge>
                  </div>
                </>
              ) : (
                <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 px-6 text-center">
                  <IconVideoOff className="mb-1 h-6 w-6 text-subtle" />
                  <p className="text-sm font-medium text-muted">Camera feed unavailable</p>
                  <p className="max-w-sm text-xs text-subtle">
                    {backendOnline
                      ? "No camera signal. Check the camera source in Settings."
                      : <>Start the backend at <code className="font-mono text-muted">{API_LABEL}</code></>}
                  </p>
                </div>
              )}
            </div>
          </Card>

          <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
            <StatTile label="FHP ratio" value={((status?.fhp_ratio ?? 0) * 100).toFixed(1)} unit="%"
              hint="Ear ahead of shoulder" icon={<IconActivity />} color={TONE.info} />
            <StatTile label="Slump" value={(status?.slump_angle ?? 0).toFixed(1)} unit="°"
              hint="Forward lean (reclining = 0)" icon={<IconActivity />} color={TONE.away} />
            <StatTile label="Arm raise" value={(status?.arm_raise_angle ?? 0).toFixed(1)} unit="°"
              hint="Upper arm from torso" icon={<IconActivity />} color={TONE.bad} />
            <StatTile label="Shoulder sym." value={((status?.shoulder_sym ?? 0) * 100).toFixed(1)} unit="%"
              hint="Left / right height gap" icon={<IconActivity />} color={TONE.accent} />
          </div>
        </div>

        {/* ── Right: state, risk, system ── */}
        <div className="space-y-5 lg:col-span-4">
          <Card className="p-5">
            <p className="text-xs font-medium text-muted">Current posture</p>
            <div className="mt-2 flex items-center gap-3" aria-live="polite">
              <span className="h-3 w-3 shrink-0 rounded-full transition-colors"
                style={{ background: cfg.color, boxShadow: `0 0 0 4px ${alpha(cfg.color, 15)}` }} aria-hidden="true" />
              <p className="text-3xl font-semibold tracking-tight transition-colors" style={{ color: cfg.color }}>{cfg.label}</p>
            </div>
            <p className="mt-2 text-sm text-muted">{cfg.hint}</p>

            <div className="my-5 h-px bg-line" />

            <p className="text-xs font-medium text-muted">Weighted risk score</p>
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
            <p className="mb-4 text-xs font-medium text-muted">System</p>
            <div className="divide-y divide-line">
              <SystemRow icon={<IconTarget />} label="Calibration"
                value={!status ? "—" : status.is_calibrated ? "Personalised" : "Required"}
                color={!status ? TONE.idle : status.is_calibrated ? TONE.good : TONE.warn} />
              <SystemRow icon={<IconUser />} label="Presence"
                value={status?.is_standing ? "Away" : status ? "Sitting" : "—"}
                color={status?.is_standing ? TONE.away : status ? TONE.info : TONE.idle} />
              <SystemRow icon={<IconServer />} label="Backend"
                value={backendOnline ? "Online" : "Offline"}
                color={backendOnline ? TONE.good : TONE.idle} />
            </div>
          </Card>

          {!backendOnline && (
            <div className="flex items-start gap-3 rounded-xl border border-line bg-surface px-4 py-3 text-xs text-muted">
              <IconAlert className="mt-0.5 h-4 w-4 shrink-0 text-warn" />
              <span>Live values stay at zero until the backend responds on <code className="font-mono">{API_LABEL}</code>.</span>
            </div>
          )}
        </div>
      </div>
    </>
  );
}
