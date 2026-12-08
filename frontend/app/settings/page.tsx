"use client";
import { useState, useEffect, useCallback } from "react";

const API_BASE = "http://localhost:8000";

// ─── Types ────────────────────────────────────────────────────────────────────
interface Settings {
    slumpThreshold: number;
    fhpThreshold: number;
    browserNotify: boolean;
    soundAlert: boolean;
    alertIntervalMin: number;
    cameraSource: string;
    cameraCustomUrl: string;
}

const DEFAULT_SETTINGS: Settings = {
    slumpThreshold: 15,
    fhpThreshold: 0.15,
    browserNotify: false,
    soundAlert: true,
    alertIntervalMin: 10,
    cameraSource: "0",
    cameraCustomUrl: "",
};

function loadSettings(): Settings {
    if (typeof window === "undefined") return DEFAULT_SETTINGS;
    try {
        const raw = localStorage.getItem("ergoside_settings");
        return raw ? { ...DEFAULT_SETTINGS, ...JSON.parse(raw) } : DEFAULT_SETTINGS;
    } catch {
        return DEFAULT_SETTINGS;
    }
}

// ─── SVG Icons ────────────────────────────────────────────────────────────────
const Icons = {
    sensitivity: (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-5 h-5">
            <path d="M12 20V10" /><path d="M18 20V4" /><path d="M6 20v-4" />
        </svg>
    ),
    bell: (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-5 h-5">
            <path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9" /><path d="M13.73 21a2 2 0 0 1-3.46 0" />
        </svg>
    ),
    camera: (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-5 h-5">
            <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z" />
            <circle cx="12" cy="13" r="4" />
        </svg>
    ),
    calibrate: (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-5 h-5">
            <circle cx="12" cy="12" r="3" /><path d="M12 1v4M12 19v4M4.22 4.22l2.83 2.83M16.95 16.95l2.83 2.83M1 12h4M19 12h4M4.22 19.78l2.83-2.83M16.95 7.05l2.83-2.83" />
        </svg>
    ),
    trophy: (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-5 h-5">
            <path d="M6 9H4.5a2.5 2.5 0 0 1 0-5H6" /><path d="M18 9h1.5a2.5 2.5 0 0 0 0-5H18" />
            <path d="M4 22h16" /><path d="M10 14.66V17c0 .55-.47.98-.97 1.21C7.85 18.75 7 20.24 7 22" />
            <path d="M14 14.66V17c0 .55.47.98.97 1.21C16.15 18.75 17 20.24 17 22" />
            <path d="M18 2H6v7a6 6 0 0 0 12 0V2z" />
        </svg>
    ),
    exercise: (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-5 h-5">
            <circle cx="12" cy="5" r="2" />
            <path d="M10 22v-5l-1-1v-4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v4l-1 1v5" />
            <path d="M7 9h-.5a.5.5 0 0 0 0 1L7 10" /><path d="M17 9h.5a.5.5 0 0 1 0 1L17 10" />
        </svg>
    ),
    check: (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2.5} strokeLinecap="round" strokeLinejoin="round" className="w-4 h-4">
            <polyline points="20 6 9 17 4 12" />
        </svg>
    ),
    wifi: (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-5 h-5">
            <path d="M5 12.55a11 11 0 0 1 14.08 0" /><path d="M1.42 9a16 16 0 0 1 21.16 0" />
            <path d="M8.53 16.11a6 6 0 0 1 6.95 0" /><circle cx="12" cy="20" r="1" />
        </svg>
    ),
    volume: (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-5 h-5">
            <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
            <path d="M15.54 8.46a5 5 0 0 1 0 7.07" /><path d="M19.07 4.93a10 10 0 0 1 0 14.14" />
        </svg>
    ),
    bolt: (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-5 h-5">
            <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2" />
        </svg>
    ),
    lock: (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-3.5 h-3.5">
            <rect x="3" y="11" width="18" height="11" rx="2" ry="2" /><path d="M7 11V7a5 5 0 0 1 10 0v4" />
        </svg>
    ),
    save: (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round" className="w-4 h-4">
            <path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z" />
            <polyline points="17 21 17 13 7 13 7 21" /><polyline points="7 3 7 8 15 8" />
        </svg>
    ),
};

// ─── Section Card ─────────────────────────────────────────────────────────────
function SectionCard({ title, subtitle, icon, children, accent = "#4F7CFF" }: {
    title: string; subtitle: string; icon: React.ReactNode; children: React.ReactNode; accent?: string;
}) {
    return (
        <div className="bg-white rounded-3xl border border-slate-100 shadow-sm overflow-hidden">
            {/* Card header */}
            <div className="px-7 pt-7 pb-5 border-b border-slate-50 flex items-center gap-4">
                <div className="w-10 h-10 rounded-2xl flex items-center justify-center flex-shrink-0"
                    style={{ background: `${accent}14`, color: accent }}>
                    {icon}
                </div>
                <div>
                    <h2 className="font-extrabold text-slate-900 text-sm leading-tight">{title}</h2>
                    <p className="text-slate-400 text-xs font-medium mt-0.5">{subtitle}</p>
                </div>
            </div>
            <div className="px-7 py-5">{children}</div>
        </div>
    );
}

// ─── Toggle ───────────────────────────────────────────────────────────────────
function Toggle({ checked, onChange, label, sub, disabled }: {
    checked: boolean; onChange: (v: boolean) => void; label: string; sub?: string; disabled?: boolean;
}) {
    return (
        <div className={`flex items-center justify-between py-3.5 ${disabled ? "opacity-40" : ""}`}>
            <div>
                <p className="text-sm font-semibold text-slate-700">{label}</p>
                {sub && <p className="text-xs text-slate-400 mt-0.5">{sub}</p>}
            </div>
            <button
                onClick={() => !disabled && onChange(!checked)}
                disabled={disabled}
                className="relative w-12 h-6 rounded-full transition-all duration-300 focus:outline-none flex-shrink-0"
                style={{ background: checked ? "linear-gradient(135deg,#4F7CFF,#A855F7)" : "#E2E8F0" }}
                role="switch" aria-checked={checked}
            >
                <span className="absolute top-0.5 w-5 h-5 bg-white rounded-full shadow transition-all duration-300"
                    style={{ left: checked ? "calc(100% - 22px)" : "2px" }} />
            </button>
        </div>
    );
}

// ─── Slider ───────────────────────────────────────────────────────────────────
function Slider({ value, min, max, step, onChange, label, unit, format }: {
    value: number; min: number; max: number; step: number;
    onChange: (v: number) => void; label: string; unit: string; format?: (v: number) => string;
}) {
    const pct = ((value - min) / (max - min)) * 100;
    const display = format ? format(value) : `${value}`;
    return (
        <div className="py-4">
            <div className="flex justify-between items-center mb-4">
                <p className="text-sm font-semibold text-slate-700">{label}</p>
                <div className="text-xs font-extrabold px-3 py-1 rounded-lg border border-indigo-200 bg-indigo-50 text-indigo-600 tabular-nums">
                    {display}{unit}
                </div>
            </div>
            <div className="relative h-1.5 bg-slate-100 rounded-full">
                <div className="absolute h-1.5 rounded-full" style={{
                    width: `${pct}%`, background: "linear-gradient(90deg,#4F7CFF,#A855F7)"
                }} />
                <input type="range" min={min} max={max} step={step} value={value}
                    onChange={e => onChange(Number(e.target.value))}
                    className="absolute inset-0 w-full opacity-0 cursor-pointer h-full"
                />
                <div className="absolute w-4 h-4 bg-white rounded-full shadow-md border-2 border-indigo-400 top-1/2 -translate-y-1/2 pointer-events-none"
                    style={{ left: `calc(${pct}% - 8px)` }} />
            </div>
            <div className="flex justify-between text-xs text-slate-300 mt-2 tabular-nums font-medium">
                <span>{min}{unit}</span><span>{max}{unit}</span>
            </div>
        </div>
    );
}

// ─── Hint Box ─────────────────────────────────────────────────────────────────
function Hint({ children }: { children: React.ReactNode }) {
    return (
        <div className="rounded-xl bg-slate-50 border border-slate-100 px-4 py-3 text-xs text-slate-500 font-medium leading-relaxed">
            {children}
        </div>
    );
}

// ─── Main Page ────────────────────────────────────────────────────────────────
export default function SettingsPage() {
    const [settings, setSettings] = useState<Settings>(DEFAULT_SETTINGS);
    const [calibStatus, setCalibStatus] = useState<{ is_calibrated: boolean } | null>(null);
    const [calibrating, setCalibrating] = useState(false);
    const [calibProgress, setCalibProgress] = useState(0);
    const [notifyPerm, setNotifyPerm] = useState<NotificationPermission>("default");
    const [saved, setSaved] = useState(false);
    const [cameraInput, setCameraInput] = useState("0");
    const [backendOnline, setBackendOnline] = useState(false);

    useEffect(() => {
        // 1. Load local UI-only settings (notify, sounds, etc)
        const s = loadSettings();
        setSettings(s);
        setCameraInput(s.cameraSource === "custom" ? s.cameraCustomUrl : s.cameraSource);
        
        if (typeof Notification !== "undefined") setNotifyPerm(Notification.permission);

        // 2. Sync with backend settings (thresholds, camera)
        async function syncSettings() {
            try {
                const [statusRes, settingsRes] = await Promise.all([
                    fetch(`${API_BASE}/status`),
                    fetch(`${API_BASE}/settings`)
                ]);
                
                if (statusRes.ok) {
                    const status = await statusRes.json();
                    setCalibStatus({ is_calibrated: status.is_calibrated });
                    setBackendOnline(true);
                }

                if (settingsRes.ok) {
                    const beSettings = await settingsRes.json();
                    setSettings(prev => ({
                        ...prev,
                        slumpThreshold: beSettings.slump_threshold ?? prev.slumpThreshold,
                        fhpThreshold: beSettings.fhp_threshold ?? prev.fhpThreshold,
                        cameraSource: beSettings.camera_source === "custom" || !["0","1","2","3"].includes(beSettings.camera_source) ? "custom" : beSettings.camera_source,
                        cameraCustomUrl: beSettings.camera_source === "custom" || !["0","1","2","3"].includes(beSettings.camera_source) ? beSettings.camera_source : prev.cameraCustomUrl
                    }));
                    if (beSettings.camera_source) {
                        setCameraInput(beSettings.camera_source);
                    }
                }
            } catch (err) {
                console.error("Failed to sync with backend:", err);
                setBackendOnline(false);
            }
        }
        syncSettings();
    }, []);

    const update = useCallback(<K extends keyof Settings>(key: K, val: Settings[K]) => {
        setSettings(prev => ({ ...prev, [key]: val }));
    }, []);

    const handleSave = async () => {
        // Save UI settings to localStorage
        localStorage.setItem("ergoside_settings", JSON.stringify(settings));

        // Push thresholds to backend
        try {
            await fetch(`${API_BASE}/settings`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    slump_threshold: settings.slumpThreshold,
                    fhp_threshold: settings.fhpThreshold
                })
            });
        } catch (err) {
            console.error("Failed to save to backend:", err);
        }

        setSaved(true);
        setTimeout(() => setSaved(false), 2500);
    };

    const handleRequestNotify = async () => {
        if (typeof Notification === "undefined") return;
        const perm = await Notification.requestPermission();
        setNotifyPerm(perm);
        if (perm === "granted") update("browserNotify", true);
    };

    const handleCalibrate = async () => {
        setCalibrating(true);
        setCalibProgress(0);
        try { await fetch(`${API_BASE}/calibrate`, { method: "POST" }); } catch {/* offline */ }
        const interval = setInterval(() => {
            setCalibProgress(p => {
                if (p >= 100) { clearInterval(interval); return 100; }
                return p + (100 / 50);
            });
        }, 100);
        setTimeout(() => {
            setCalibrating(false);
            fetch(`${API_BASE}/status`).then(r => r.json())
                .then(d => setCalibStatus({ is_calibrated: d.is_calibrated })).catch(() => { });
        }, 5500);
    };

    const handleCameraApply = async () => {
        const input = cameraInput.trim();
        const isIndex = ["0", "1", "2", "3"].includes(input);
        
        let sourceToSave = input;
        if (isIndex) { 
            update("cameraSource", input); 
            update("cameraCustomUrl", ""); 
        } else { 
            update("cameraSource", "custom"); 
            update("cameraCustomUrl", input); 
        }

        // Push camera change to backend
        try {
            await fetch(`${API_BASE}/camera`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ source: input })
            });
        } catch (err) {
            console.error("Failed to apply camera to backend:", err);
        }
    };

    return (
        <main className="min-h-screen p-6 md:p-10"
            style={{ background: "linear-gradient(145deg,#F0F4FF 0%,#FAF5FF 50%,#F0FDF4 100%)", fontFamily: "var(--font-jakarta,'Plus Jakarta Sans',sans-serif)" }}>

            {/* ── Header ── */}
            <div className="mb-8 flex flex-col md:flex-row md:items-start md:justify-between gap-4">
                <div>
                    <a href="/" className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-400 hover:text-indigo-500 transition mb-3">
                        ← Back to Dashboard
                    </a>
                    <h1 className="text-4xl font-extrabold text-slate-900 tracking-tight leading-none">
                        Configuration &{" "}
                        <span style={{ background: "linear-gradient(135deg,#4F7CFF,#A855F7)", WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent" }}>
                            Settings
                        </span>
                    </h1>
                    <p className="text-slate-400 mt-2 text-sm font-medium">ปรับแต่งระบบให้เข้ากับร่างกายและสภาพแวดล้อมของคุณ</p>
                </div>

                <button onClick={handleSave}
                    className="self-start flex items-center gap-2 px-6 py-2.5 rounded-xl font-bold text-sm text-white shadow-md transition-all active:scale-95 hover:opacity-90"
                    style={{ background: saved ? "linear-gradient(135deg,#22C55E,#16A34A)" : "linear-gradient(135deg,#4F7CFF,#A855F7)" }}>
                    {saved ? <>{Icons.check} Saved</> : <>{Icons.save} Save Settings</>}
                </button>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">

                {/* ── Posture Sensitivity ── */}
                <SectionCard title="Posture Sensitivity" subtitle="ปรับค่า threshold สำหรับการตรวจจับท่านั่งที่ผิด" icon={Icons.sensitivity} accent="#4F7CFF">
                    <div className="divide-y divide-slate-50">
                        <Slider label="Slump Angle Threshold" value={settings.slumpThreshold}
                            min={5} max={30} step={1} unit="°" onChange={v => update("slumpThreshold", v)} />
                        <Slider label="Forward Head Posture Ratio" value={settings.fhpThreshold}
                            min={0.05} max={0.40} step={0.01} unit="" format={v => v.toFixed(2)}
                            onChange={v => update("fhpThreshold", v)} />
                    </div>
                    <div className="mt-4">
                        <Hint>
                            <span className="font-bold text-slate-600">Current thresholds:</span>{" "}
                            Warn when Slump &gt; <span className="font-bold text-indigo-600">{settings.slumpThreshold}°</span>{" "}
                            or FHP Ratio &gt; <span className="font-bold text-indigo-600">{settings.fhpThreshold.toFixed(2)}</span>
                            <span className="block mt-1 text-slate-400">Lower values = more sensitive detection</span>
                        </Hint>
                    </div>
                </SectionCard>

                {/* ── Notifications ── */}
                <SectionCard title="Notifications" subtitle="ตั้งค่าการแจ้งเตือนเมื่อนั่งผิดท่า" icon={Icons.bell} accent="#A855F7">
                    <div className="divide-y divide-slate-50">
                        {/* Browser notify */}
                        <div className="flex items-center justify-between py-3.5">
                            <div className="flex items-center gap-3">
                                <div className="w-8 h-8 rounded-xl bg-purple-50 text-purple-400 flex items-center justify-center">{Icons.wifi}</div>
                                <div>
                                    <p className="text-sm font-semibold text-slate-700">Browser Notifications</p>
                                    <p className="text-xs mt-0.5 font-medium"
                                        style={{ color: notifyPerm === "granted" ? "#22C55E" : notifyPerm === "denied" ? "#F43F5E" : "#94A3B8" }}>
                                        {notifyPerm === "granted" ? "Permission granted" : notifyPerm === "denied" ? "Blocked in browser" : "Permission required"}
                                    </p>
                                </div>
                            </div>
                            {notifyPerm === "granted"
                                ? <Toggle checked={settings.browserNotify} onChange={v => update("browserNotify", v)} label="" />
                                : <button onClick={handleRequestNotify}
                                    className="text-xs font-bold px-4 py-1.5 rounded-full border transition hover:bg-slate-50 text-slate-600 border-slate-200">
                                    Enable
                                </button>
                            }
                        </div>

                        {/* Sound */}
                        <div className="flex items-center justify-between py-3.5">
                            <div className="flex items-center gap-3">
                                <div className="w-8 h-8 rounded-xl bg-blue-50 text-blue-400 flex items-center justify-center">{Icons.volume}</div>
                                <div>
                                    <p className="text-sm font-semibold text-slate-700">Sound Alert</p>
                                    <p className="text-xs text-slate-400 mt-0.5">เสียงเตือนเมื่อเข้าสู่สถานะ BAD หรือ CRITICAL</p>
                                </div>
                            </div>
                            <Toggle checked={settings.soundAlert} onChange={v => update("soundAlert", v)} label="" />
                        </div>

                        {/* Frequency */}
                        <div className="pt-4 pb-1">
                            <p className="text-sm font-semibold text-slate-700 mb-3">Alert Repeat Interval</p>
                            <div className="grid grid-cols-4 gap-2">
                                {[5, 10, 15, 30].map(m => (
                                    <button key={m} onClick={() => update("alertIntervalMin", m)}
                                        className="py-2.5 rounded-xl text-sm font-bold transition-all border"
                                        style={settings.alertIntervalMin === m
                                            ? { background: "linear-gradient(135deg,#4F7CFF,#A855F7)", color: "white", borderColor: "transparent" }
                                            : { background: "white", color: "#64748B", borderColor: "#E2E8F0" }}>
                                        {m}m
                                    </button>
                                ))}
                            </div>
                            <p className="text-xs text-slate-400 mt-3">Re-alert every {settings.alertIntervalMin} minutes while bad posture persists</p>
                        </div>
                    </div>
                </SectionCard>

                {/* ── Camera Source ── */}
                <SectionCard title="Camera Source" subtitle="เลือกกล้องหรือใส่ URL สำหรับ IP Camera / DroidCam" icon={Icons.camera} accent="#0EA5E9">
                    <div className="space-y-5">
                        {/* Quick select */}
                        <div>
                            <p className="text-xs font-bold text-slate-400 uppercase tracking-widest mb-2.5">Index</p>
                            <div className="grid grid-cols-4 gap-2">
                                {["0", "1", "2", "3"].map(i => (
                                    <button key={i} onClick={() => setCameraInput(i)}
                                        className="py-3 rounded-xl text-sm font-bold transition-all border"
                                        style={cameraInput === i
                                            ? { background: "linear-gradient(135deg,#0EA5E9,#4F7CFF)", color: "white", borderColor: "transparent" }
                                            : { background: "white", color: "#64748B", borderColor: "#E2E8F0" }}>
                                        {i}
                                    </button>
                                ))}
                            </div>
                        </div>

                        {/* URL */}
                        <div>
                            <p className="text-xs font-bold text-slate-400 uppercase tracking-widest mb-2.5">IP Camera / DroidCam URL</p>
                            <div className="flex gap-2">
                                <input type="text" value={cameraInput} onChange={e => setCameraInput(e.target.value)}
                                    placeholder="http://192.168.x.x:4747/video"
                                    className="flex-1 text-sm px-4 py-2.5 rounded-xl border border-slate-200 bg-slate-50 text-slate-700 placeholder-slate-300 focus:outline-none focus:border-sky-300 focus:bg-white transition font-medium" />
                                <button onClick={handleCameraApply}
                                    className="px-5 py-2.5 rounded-xl text-sm font-bold text-white flex-shrink-0"
                                    style={{ background: "linear-gradient(135deg,#0EA5E9,#4F7CFF)" }}>
                                    Apply
                                </button>
                            </div>
                        </div>

                        {/* Status */}
                        <div className="flex items-center gap-2.5 px-4 py-3 rounded-xl bg-slate-50 border border-slate-100">
                            <div className="w-2 h-2 rounded-full bg-sky-400 flex-shrink-0" style={{ boxShadow: "0 0 0 3px #E0F2FE" }} />
                            <p className="text-xs font-semibold text-slate-600">
                                Active:{" "}
                                <span className="text-sky-500">
                                    {settings.cameraSource === "custom" ? settings.cameraCustomUrl || "—" : `Camera index ${settings.cameraSource}`}
                                </span>
                            </p>
                        </div>
                    </div>
                </SectionCard>

                {/* ── Calibration ── */}
                <SectionCard title="Calibration" subtitle="จัดการค่ามาตรฐานร่างกายที่บันทึกไว้" icon={Icons.calibrate} accent="#10B981">
                    <div className="space-y-4">
                        {/* Status pill */}
                        <div className={`flex items-center gap-4 p-4 rounded-2xl border ${calibStatus === null ? "bg-slate-50 border-slate-100" :
                            calibStatus.is_calibrated ? "bg-emerald-50 border-emerald-100" : "bg-amber-50 border-amber-100"
                            }`}>
                            <div className={`w-2 h-2 rounded-full flex-shrink-0 ${calibStatus === null ? "bg-slate-300" :
                                calibStatus.is_calibrated ? "bg-emerald-400" : "bg-amber-400"
                                }`} style={calibStatus?.is_calibrated ? { boxShadow: "0 0 0 4px #D1FAE5" } : {}} />
                            <div>
                                <p className="text-sm font-bold text-slate-700">
                                    {calibStatus === null ? "Backend offline" :
                                        calibStatus.is_calibrated ? "Calibrated" : "Not calibrated"}
                                </p>
                                <p className="text-xs text-slate-400 mt-0.5">
                                    {calibStatus === null ? "Cannot reach backend at localhost:8000" :
                                        calibStatus.is_calibrated ? "Body baseline recorded and ready" : "Please run calibration before use"}
                                </p>
                            </div>
                        </div>

                        {/* Progress bar during calibration */}
                        {calibrating && (
                            <div className="space-y-2">
                                <div className="flex justify-between text-xs font-semibold text-slate-500">
                                    <span>Calibrating — sit straight and stay still</span>
                                    <span className="text-indigo-500">{Math.round(calibProgress)}%</span>
                                </div>
                                <div className="h-1.5 bg-slate-100 rounded-full overflow-hidden">
                                    <div className="h-1.5 rounded-full transition-all"
                                        style={{ width: `${calibProgress}%`, background: "linear-gradient(90deg,#4F7CFF,#10B981)" }} />
                                </div>
                            </div>
                        )}

                        {/* Button */}
                        <button onClick={handleCalibrate} disabled={calibrating || calibStatus === null}
                            className="w-full py-3 rounded-2xl text-sm font-bold text-white transition-all active:scale-95 disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center gap-2"
                            style={{ background: calibrating ? "#94A3B8" : "linear-gradient(135deg,#4F7CFF,#10B981)" }}>
                            {Icons.calibrate}
                            {calibrating ? "Calibrating…" : "Start Calibration"}
                        </button>

                        <Hint>
                            Sit in your best upright posture — head neutral, back straight — then press Start. The system will record your body baseline over 5 seconds.
                        </Hint>
                    </div>
                </SectionCard>
            </div>

            <p className="text-center text-xs text-slate-300 mt-10 font-medium">
                ErgoSide Posture Monitor · Settings saved to local storage
            </p>
        </main>
    );
}
