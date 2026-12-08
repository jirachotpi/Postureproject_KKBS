"use client";
import { useEffect, useState } from "react";

import { API_BASE } from "./lib/api";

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
}

// ─── Palette ──────────────────────────────────────────────────────────────────
const STATE_CONFIG: Record<string, { color: string; bg: string; border: string; label: string }> = {
  GOOD: { color: "#22C55E", bg: "#F0FDF4", border: "#BBF7D0", label: "Good" },
  WARNING: { color: "#F59E0B", bg: "#FFFBEB", border: "#FDE68A", label: "Warning" },
  BAD: { color: "#F97316", bg: "#FFF7ED", border: "#FDBA74", label: "Bad" },
  CRITICAL: { color: "#F43F5E", bg: "#FFF1F2", border: "#FECDD3", label: "Critical" },
  AWAY: { color: "#6366F1", bg: "#EEF2FF", border: "#C7D2FE", label: "Away" },
  NO_PERSON: { color: "#64748B", bg: "#F8FAFC", border: "#CBD5E1", label: "No person" },
  TRACKING: { color: "#64748B", bg: "#F8FAFC", border: "#CBD5E1", label: "Tracking" },
  OFFLINE: { color: "#94A3B8", bg: "#F8FAFC", border: "#E2E8F0", label: "Offline" },
};

const METRIC_LABEL: Record<string, string> = {
  head: "Head / FHP", spine: "Spine / Slump", arm: "Arm Raise", shoulder: "Shoulder Sym.",
};

// ─── Icons ────────────────────────────────────────────────────────────────────
const Icons = {
  activity: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-4 h-4"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12" /></svg>,
  user: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-4 h-4"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2" /><circle cx="12" cy="7" r="4" /></svg>,
  zap: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-4 h-4"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2" /></svg>,
  calibrate: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round" className="w-4 h-4"><circle cx="12" cy="12" r="3" /><path d="M12 1v4M12 19v4M4.22 4.22l2.83 2.83M16.95 16.95l2.83 2.83M1 12h4M19 12h4M4.22 19.78l2.83-2.83M16.95 7.05l2.83-2.83" /></svg>,
  video: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-4 h-4"><polygon points="23 7 16 12 23 17 23 7" /><rect x="1" y="5" width="15" height="14" rx="2" /></svg>,
};

// ─── Risk Score Gauge ─────────────────────────────────────────────────────────
function RiskGauge({ score }: { score: number }) {
  const r = 54, cx = 80, cy = 78;
  const circ = Math.PI * r;           // half-circle arc length
  // Map score 0→100 to stroke-dasharray fill
  const fill = ((100 - score) / 100) * circ;
  const color =
    score < 28 ? "#22C55E" :
      score < 50 ? "#F59E0B" :
        score < 75 ? "#F97316" : "#F43F5E";
  const label =
    score < 28 ? "Great" :
      score < 50 ? "Fair" :
        score < 75 ? "Poor" : "Critical";

  return (
    <div className="flex flex-col items-center">
      <svg width={160} height={92} viewBox="0 0 160 92">
        {/* Track */}
        <path d="M14 78 A66 66 0 0 1 146 78" fill="none" stroke="#F1F5F9" strokeWidth={14} strokeLinecap="round" />
        {/* Fill */}
        <path d="M14 78 A66 66 0 0 1 146 78" fill="none" stroke={color} strokeWidth={14} strokeLinecap="round"
          strokeDasharray={`${circ - fill} ${circ}`} />
        <text x={cx} y={cy - 10} textAnchor="middle" fill="#0F172A" fontSize={30} fontWeight="800">{Math.round(score)}</text>
        <text x={cx} y={cy + 10} textAnchor="middle" fill="#94A3B8" fontSize={10}>/100 RISK</text>
      </svg>
      <span className="text-sm font-extrabold -mt-1" style={{ color }}>{label}</span>
    </div>
  );
}

// ─── Per-Metric Bar ───────────────────────────────────────────────────────────
function MetricBar({ metric, score, stateKey }: { metric: string; score: number; stateKey: string }) {
  const cfg = STATE_CONFIG[stateKey] ?? STATE_CONFIG.OFFLINE;
  return (
    <div>
      <div className="flex justify-between items-center mb-1">
        <span className="text-xs font-semibold text-slate-500">{METRIC_LABEL[metric] ?? metric}</span>
        <span className="text-xs font-extrabold px-2 py-0.5 rounded-full"
          style={{ background: cfg.bg, color: cfg.color, border: `1px solid ${cfg.border}` }}>
          {cfg.label}
        </span>
      </div>
      <div className="h-2 rounded-full bg-slate-100 overflow-hidden">
        <div className="h-2 rounded-full transition-all duration-500"
          style={{ width: `${Math.min(score, 100)}%`, background: cfg.color }} />
      </div>
    </div>
  );
}

// ─── Small Metric Chip ────────────────────────────────────────────────────────
function MetricChip({ label, value, unit, accent }: {
  label: string; value: string | number; unit?: string; accent: string;
}) {
  return (
    <div className="bg-white rounded-2xl border border-slate-100 shadow-sm p-4 flex items-center gap-3">
      <div className="w-8 h-8 rounded-xl flex items-center justify-center flex-shrink-0"
        style={{ background: `${accent}18`, color: accent }}>
        {Icons.activity}
      </div>
      <div className="min-w-0">
        <p className="text-[10px] font-bold text-slate-400 uppercase tracking-widest truncate">{label}</p>
        <p className="text-lg font-extrabold text-slate-900 leading-none mt-0.5">
          {value}<span className="text-xs font-semibold text-slate-400 ml-0.5">{unit}</span>
        </p>
      </div>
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
        const res = await fetch(`${API_BASE}/status`, { cache: "no-store" });
        const data: Status = await res.json();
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

  const stateKey = status?.state ?? "OFFLINE";
  const cfg = STATE_CONFIG[stateKey] ?? STATE_CONFIG.OFFLINE;
  const riskScore = status?.risk_score ?? 0;
  const mScores = status?.metric_scores ?? { head: 0, spine: 0, arm: 0, shoulder: 0 };
  const mStates = status?.metric_states ?? { head: "GOOD", spine: "GOOD", arm: "GOOD", shoulder: "GOOD" };

  return (
    <main
      className="min-h-screen p-4 sm:p-6 md:p-8"
      style={{
        background: "linear-gradient(145deg,#F0F4FF 0%,#FAF5FF 50%,#F0FDF4 100%)",
        fontFamily: "var(--font-jakarta,'Plus Jakarta Sans',sans-serif)",
      }}
    >
      {/* ── Page Title ── */}
      <div className="mb-5 flex items-center justify-between">
        <div>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-slate-900 tracking-tight">
            Live{" "}
            <span style={{ background: "linear-gradient(135deg,#4F7CFF,#A855F7)", WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent" }}>
              Dashboard
            </span>
          </h1>
          <p className="text-slate-400 text-sm font-medium mt-1">Real-time posture monitoring · Weighted Risk Engine</p>
        </div>
        <div className={`flex items-center gap-2 px-3 py-1.5 rounded-full border text-xs font-bold transition-all ${backendOnline ? "bg-emerald-50 border-emerald-200 text-emerald-600" : "bg-slate-50 border-slate-200 text-slate-400"}`}>
          <div className={`w-1.5 h-1.5 rounded-full ${backendOnline ? "bg-emerald-400 animate-pulse" : "bg-slate-300"}`} />
          {backendOnline ? "Online" : "Offline"}
        </div>
      </div>

      {/* ── Main Grid ── */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">

        {/* ── Video Feed ── */}
        <div className="lg:col-span-2 bg-white rounded-3xl border border-slate-100 shadow-sm overflow-hidden">
          <div className="flex items-center justify-between px-5 py-4 border-b border-slate-50">
            <div className="flex items-center gap-2.5">
              <div className="w-8 h-8 rounded-xl flex items-center justify-center bg-indigo-50 text-indigo-400">
                {Icons.video}
              </div>
              <div>
                <p className="text-sm font-bold text-slate-800">Live Camera Feed</p>
                <p className="text-xs text-slate-400">MediaPipe · Adaptive Risk Engine</p>
              </div>
            </div>
            <button
              id="calibrate-btn"
              onClick={handleCalibrate}
              disabled={calibrating || !backendOnline}
              className="flex items-center gap-1.5 px-4 py-2 rounded-xl text-xs font-bold text-white transition-all active:scale-95 disabled:opacity-50"
              style={{ background: calibrating ? "#94A3B8" : "linear-gradient(135deg,#4F7CFF,#A855F7)" }}
            >
              {Icons.calibrate}
              {calibrating ? "Calibrating…" : "Calibrate"}
            </button>
          </div>
          {backendOnline && status?.camera_online !== false ? (
            <div className="w-full bg-slate-50 flex items-center justify-center">
              {/* MJPEG stream from the backend: next/image cannot render it */}
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={`${API_BASE}/video_feed`}
                alt="Posture Feed"
                className="w-full h-auto object-contain"
              />
            </div>
          ) : (
            <div className="w-full aspect-video bg-gradient-to-br from-slate-50 to-slate-100 flex flex-col items-center justify-center gap-3">
              <div className="w-12 h-12 rounded-2xl bg-slate-200 flex items-center justify-center text-slate-400">
                {Icons.video}
              </div>
              <p className="text-sm font-semibold text-slate-400">Camera feed unavailable</p>
              <p className="text-xs text-slate-300">
                {backendOnline ? "No camera signal. Check the camera source in Settings." : `Start the backend at ${API_BASE}`}
              </p>
            </div>
          )}
        </div>

        {/* ── Right Panel ── */}
        <div className="flex flex-col gap-4">

          {/* ── Current State Card ── */}
          <div className="bg-white rounded-3xl border shadow-sm p-5 transition-all" style={{ borderColor: cfg.border }}>
            <p className="text-xs font-bold text-slate-400 uppercase tracking-widest mb-3">Overall State</p>
            <div className="flex items-center gap-3 mb-2">
              <div className="w-3 h-3 rounded-full flex-shrink-0"
                style={{ background: cfg.color, boxShadow: `0 0 0 4px ${cfg.border}` }} />
              <h2 className="text-3xl font-black tracking-tight uppercase" style={{ color: cfg.color }}>
                {cfg.label}
              </h2>
            </div>
            <p className="text-xs font-medium text-slate-400">
              {stateKey === "GOOD" && "Posture is within acceptable range."}
              {stateKey === "WARNING" && "Minor deviation detected. Adjust soon."}
              {stateKey === "BAD" && "Prolonged bad posture. Please correct."}
              {stateKey === "CRITICAL" && "Extended poor posture — take a break!"}
              {stateKey === "AWAY" && "User is standing or away from desk."}
              {stateKey === "NO_PERSON" && "No one in view. Sit side-on to the camera."}
              {stateKey === "TRACKING" && "Looking for ear, shoulder and hip…"}
              {stateKey === "OFFLINE" && "Backend is not running."}
            </p>
          </div>

          {/* ── Risk Score Gauge ── */}
          <div className="bg-white rounded-3xl border border-slate-100 shadow-sm p-5">
            <p className="text-xs font-bold text-slate-400 uppercase tracking-widest mb-3">Weighted Risk Score</p>
            <div className="flex justify-center">
              <RiskGauge score={riskScore} />
            </div>

            {/* Per-metric bars */}
            <div className="mt-4 space-y-3">
              {(["head", "spine", "arm", "shoulder"] as const).map((k) => (
                <MetricBar key={k} metric={k} score={mScores[k]} stateKey={mStates[k]} />
              ))}
            </div>
          </div>

          {/* ── Raw Metric Chips ── */}
          <div className="grid grid-cols-2 gap-3">
            <MetricChip label="FHP Ratio" value={((status?.fhp_ratio ?? 0) * 100).toFixed(1)} unit="%" accent="#4F7CFF" />
            <MetricChip label="Slump" value={(status?.slump_angle ?? 0).toFixed(1)} unit="°" accent="#A855F7" />
            <MetricChip label="Arm Raise" value={(status?.arm_raise_angle ?? 0).toFixed(1)} unit="°" accent="#F97316" />
            <MetricChip label="Sh. Sym." value={((status?.shoulder_sym ?? 0) * 100).toFixed(1)} unit="%" accent="#EC4899" />
          </div>

          {/* ── System Status ── */}
          <div className="bg-white rounded-3xl border border-slate-100 shadow-sm p-5">
            <p className="text-xs font-bold text-slate-400 uppercase tracking-widest mb-4">System</p>
            <div className="space-y-3">
              {/* Calibration */}
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2.5">
                  <div className="w-7 h-7 rounded-lg flex items-center justify-center"
                    style={{ background: status?.is_calibrated ? "#F0FDF4" : "#FFF8EB", color: status?.is_calibrated ? "#22C55E" : "#F59E0B" }}>
                    {Icons.calibrate}
                  </div>
                  <span className="text-sm font-semibold text-slate-600">Calibration</span>
                </div>
                <span className="text-xs font-extrabold px-2.5 py-1 rounded-full"
                  style={status?.is_calibrated
                    ? { background: "#F0FDF4", color: "#22C55E" }
                    : { background: "#FFF8EB", color: "#F59E0B" }}>
                  {status?.is_calibrated ? "Personalised ✓" : "Required"}
                </span>
              </div>
              <div className="h-px bg-slate-50" />
              {/* Presence */}
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2.5">
                  <div className="w-7 h-7 rounded-lg flex items-center justify-center bg-blue-50 text-blue-400">{Icons.user}</div>
                  <span className="text-sm font-semibold text-slate-600">Presence</span>
                </div>
                <span className="text-xs font-extrabold px-2.5 py-1 rounded-full bg-slate-50 text-slate-500">
                  {status?.is_standing ? "Away" : status ? "Sitting" : "—"}
                </span>
              </div>
              <div className="h-px bg-slate-50" />
              {/* Backend */}
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2.5">
                  <div className="w-7 h-7 rounded-lg flex items-center justify-center"
                    style={{ background: backendOnline ? "#F0FDF4" : "#F8FAFC", color: backendOnline ? "#22C55E" : "#94A3B8" }}>
                    {Icons.zap}
                  </div>
                  <span className="text-sm font-semibold text-slate-600">Backend</span>
                </div>
                <span className="text-xs font-extrabold px-2.5 py-1 rounded-full"
                  style={backendOnline ? { background: "#F0FDF4", color: "#22C55E" } : { background: "#F8FAFC", color: "#94A3B8" }}>
                  {backendOnline ? "Online" : "Offline"}
                </span>
              </div>
            </div>
          </div>

          {/* Calibrate CTA */}
          {!status?.is_calibrated && backendOnline && (
            <button
              id="calibrate-cta-btn"
              onClick={handleCalibrate}
              disabled={calibrating}
              className="w-full py-3.5 rounded-2xl text-sm font-bold text-white transition-all active:scale-95 disabled:opacity-60"
              style={{ background: "linear-gradient(135deg,#4F7CFF,#10B981)" }}
            >
              {calibrating ? "Calibrating… sit straight for 5s" : "🎯 Run Personalised Calibration"}
            </button>
          )}
        </div>
      </div>
    </main>
  );
}