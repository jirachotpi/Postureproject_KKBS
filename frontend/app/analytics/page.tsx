"use client";
import { useState, useEffect, useMemo } from "react";
import Link from "next/link";

import { API_BASE, toDateKey } from "../lib/api";

// ─── Types ────────────────────────────────────────────────────────────────────
interface DayData {
    total_sitting_seconds: number;
    states: { GOOD: number; WARNING: number; BAD: number; CRITICAL: number };
    ergonomic_score: number;
    breakdown: Record<string, number>;
    last_updated?: string;
}
type History = Record<string, DayData>; // keyed by "YYYY-MM-DD"

interface TodayStats {
    _id: string;
    total_sitting_seconds: number;
    states: { GOOD: number; WARNING: number; BAD: number; CRITICAL: number };
    last_updated: string;
}

// ─── Helpers ──────────────────────────────────────────────────────────────────
function formatDuration(seconds: number): string {
    if (seconds <= 0) return "0m";
    const h = Math.floor(seconds / 3600);
    const m = Math.floor((seconds % 3600) / 60);
    if (h > 0 && m > 0) return `${h}h ${m}m`;
    if (h > 0) return `${h}h`;
    return `${m}m`;
}

function getDayLabel(dateStr: string): string {
    const d = new Date(dateStr + "T00:00:00");
    return d.toLocaleDateString("en-US", { weekday: "short" });
}

function formatDateDisplay(dateStr: string): string {
    const d = new Date(dateStr + "T00:00:00");
    return d.toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });
}

function getStatusLabel(score: number): string {
    if (score >= 75) return "Good";
    if (score >= 50) return "Bad";
    return "Critical";
}

// ─── Stat Card ────────────────────────────────────────────────────────────────
function StatCard({ label, value, sub, accent }: { label: string; value: string; sub: string; accent: string }) {
    return (
        <div className="bg-white rounded-2xl p-5 shadow-sm border border-slate-100 flex flex-col gap-1">
            <p className="text-xs font-semibold text-slate-400 uppercase tracking-widest">{label}</p>
            <p className="text-3xl font-extrabold" style={{ color: accent }}>{value}</p>
            <p className="text-xs text-slate-400">{sub}</p>
        </div>
    );
}

// ─── Donut Pie Chart ──────────────────────────────────────────────────────────
interface PieSlice { label: string; value: number; color: string; bg: string }

function PieChart({ data }: { data: PieSlice[] }) {
    const total = data.reduce((s, d) => s + d.value, 0);
    if (total === 0) {
        return (
            <div className="flex items-center justify-center h-40 text-sm text-slate-400 font-medium">
                No data yet — start monitoring to see breakdown
            </div>
        );
    }

    const cx = 80, cy = 80, r = 60, innerR = 40;

    function polar(angle: number, radius: number) {
        const rad = ((angle - 90) * Math.PI) / 180;
        return { x: cx + radius * Math.cos(rad), y: cy + radius * Math.sin(rad) };
    }

    function arc(start: number, end: number) {
        const s = polar(start, r), e = polar(end, r);
        const si = polar(start, innerR), ei = polar(end, innerR);
        const lg = end - start > 180 ? 1 : 0;
        return `M${s.x} ${s.y} A${r} ${r} 0 ${lg} 1 ${e.x} ${e.y} L${ei.x} ${ei.y} A${innerR} ${innerR} 0 ${lg} 0 ${si.x} ${si.y}Z`;
    }

    const visible = data.filter(d => d.value > 0);
    const slices = visible.map((d, i) => {
        const before = visible.slice(0, i).reduce((s, v) => s + v.value, 0);
        return { ...d, startAngle: (before / total) * 360, endAngle: ((before + d.value) / total) * 360 };
    });

    return (
        <div className="flex items-center gap-8">
            <svg width={160} height={160} viewBox="0 0 160 160" className="flex-shrink-0 drop-shadow-sm">
                {slices.map((s, i) => (
                    <path key={i} d={arc(s.startAngle, s.endAngle)} fill={s.color} />
                ))}
                <circle cx={cx} cy={cy} r={innerR - 2} fill="white" />
                <text x={cx} y={cy - 5} textAnchor="middle" fill="#0F172A" fontSize={15} fontWeight="800">Today</text>
                <text x={cx} y={cy + 13} textAnchor="middle" fill="#94A3B8" fontSize={9} fontWeight="500">POSTURE</text>
            </svg>
            <div className="flex flex-col gap-3 flex-1">
                {data.map((d, i) => (
                    <div key={i} className="flex flex-col gap-1.5">
                        <div className="flex justify-between items-center">
                            <div className="flex items-center gap-2">
                                <div className="w-2 h-2 rounded-full" style={{ background: d.color }} />
                                <span className="text-sm font-semibold text-slate-600">{d.label}</span>
                            </div>
                            <span className="text-sm font-extrabold" style={{ color: d.color }}>{d.value.toFixed(1)}%</span>
                        </div>
                        <div className="h-1.5 rounded-full" style={{ background: d.bg }}>
                            <div className="h-1.5 rounded-full" style={{ width: `${d.value}%`, background: d.color }} />
                        </div>
                    </div>
                ))}
            </div>
        </div>
    );
}

// ─── Line Chart ───────────────────────────────────────────────────────────────
interface TrendPoint { day: string; good: number; bad: number; critical: number }

function LineChart({ data }: { data: TrendPoint[] }) {
    if (data.length === 0) {
        return (
            <div className="flex items-center justify-center h-40 text-sm text-slate-400 font-medium">
                No historical data yet
            </div>
        );
    }

    const W = 560, H = 180, padX = 36, padY = 20;
    const cW = W - padX * 2, cH = H - padY * 2;
    const n = data.length;

    const xi = (i: number) => padX + (n > 1 ? (i / (n - 1)) * cW : cW / 2);
    const yi = (v: number) => padY + cH - (v / 100) * cH;

    const pts = (key: "good" | "bad" | "critical") =>
        data.map((d, i) => `${xi(i)},${yi(d[key])}`).join(" ");

    const lines = [
        { key: "good" as const, color: "#4F7CFF", label: "Good" },
        { key: "bad" as const, color: "#F59E0B", label: "Bad" },
        { key: "critical" as const, color: "#F43F5E", label: "Critical" },
    ];

    return (
        <div>
            <svg width="100%" viewBox={`0 0 ${W} ${H}`} className="overflow-visible">
                {/* Grid */}
                {[0, 25, 50, 75, 100].map((v) => (
                    <g key={v}>
                        <line x1={padX} y1={yi(v)} x2={W - padX} y2={yi(v)} stroke="#E2E8F0" strokeWidth={1} />
                        <text x={padX - 8} y={yi(v) + 4} textAnchor="end" fill="#94A3B8" fontSize={9} fontFamily="sans-serif">{v}%</text>
                    </g>
                ))}
                {/* Area fills */}
                {lines.map((l) => (
                    <path key={`area-${l.key}`} d={(() => {
                        const points = data.map((d, i) => ({ x: xi(i), y: yi(d[l.key]) }));
                        const path = points.map((p, i) => `${i === 0 ? "M" : "L"}${p.x},${p.y}`).join(" ");
                        return `${path} L${xi(n - 1)},${padY + cH} L${padX},${padY + cH} Z`;
                    })()} fill={l.color} opacity={0.08} />
                ))}
                {/* Lines */}
                {lines.map((l) => (
                    <polyline key={l.key} points={pts(l.key)} fill="none" stroke={l.color} strokeWidth={2.5} strokeLinejoin="round" strokeLinecap="round" />
                ))}
                {/* Dots */}
                {lines.map((l) => (
                    <g key={`dots-${l.key}`}>
                        {data.map((d, i) => (
                            <circle key={`${l.key}-${i}`} cx={xi(i)} cy={yi(d[l.key])} r={4} fill="white" stroke={l.color} strokeWidth={2.5} />
                        ))}
                    </g>
                ))}
                {/* X Labels */}
                {data.map((d, i) => (
                    <text key={i} x={xi(i)} y={H - 3} textAnchor="middle" fill="#94A3B8" fontSize={10} fontFamily="sans-serif">{d.day}</text>
                ))}
            </svg>
            <div className="flex gap-5 mt-4 justify-center">
                {lines.map((l) => (
                    <div key={l.key} className="flex items-center gap-1.5">
                        <div className="w-4 h-1 rounded-full" style={{ background: l.color }} />
                        <span className="text-xs font-semibold text-slate-500">{l.label}</span>
                    </div>
                ))}
            </div>
        </div>
    );
}

// ─── Score Gauge ──────────────────────────────────────────────────────────────
function ScoreGauge({ score }: { score: number }) {
    const r = 54;
    const circ = Math.PI * r;
    const progress = (score / 100) * circ;
    const color = score >= 75 ? "#4F7CFF" : score >= 50 ? "#F59E0B" : "#F43F5E";
    const grade = score >= 75 ? "Excellent" : score >= 50 ? "Fair" : "Poor";

    return (
        <div className="flex flex-col items-center">
            <svg width={144} height={84} viewBox="0 0 144 84">
                <path d="M 16 72 A 54 54 0 0 1 128 72" fill="none" stroke="#F1F5F9" strokeWidth={14} strokeLinecap="round" />
                <path d="M 16 72 A 54 54 0 0 1 128 72" fill="none" stroke={color} strokeWidth={14} strokeLinecap="round"
                    strokeDasharray={`${progress} ${circ}`} />
                <text x={72} y={62} textAnchor="middle" fill="#0F172A" fontSize={28} fontWeight="800">{score}</text>
                <text x={72} y={78} textAnchor="middle" fill="#94A3B8" fontSize={10}>/100</text>
            </svg>
            <span className="text-sm font-bold mt-1" style={{ color }}>{grade}</span>
        </div>
    );
}

// ─── Status Badge ─────────────────────────────────────────────────────────────
function StatusBadge({ status }: { status: string }) {
    const map: Record<string, string> = {
        Good: "bg-blue-50 text-blue-600 border border-blue-200",
        Bad: "bg-amber-50 text-amber-600 border border-amber-200",
        Critical: "bg-rose-50 text-rose-500 border border-rose-200",
    };
    return (
        <span className={`inline-flex items-center px-3 py-0.5 rounded-full text-xs font-bold ${map[status] ?? ""}`}>
            {status}
        </span>
    );
}

// ─── Score Color ──────────────────────────────────────────────────────────────
function scoreColor(s: number) {
    return s >= 75 ? "#4F7CFF" : s >= 50 ? "#F59E0B" : "#F43F5E";
}

// ─── Main Page ────────────────────────────────────────────────────────────────
export default function AnalyticsPage() {
    const [activeTab, setActiveTab] = useState<"week" | "month">("week");
    const [history, setHistory] = useState<History>({});
    const [todayStats, setTodayStats] = useState<TodayStats | null>(null);
    const [backendOnline, setBackendOnline] = useState(false);
    const [loading, setLoading] = useState(true);

    // ── Fetch data from backend ──
    useEffect(() => {
        let cancelled = false;

        async function fetchData() {
            try {
                const [historyRes, statsRes] = await Promise.all([
                    fetch(`${API_BASE}/history`, { cache: "no-store" }),
                    fetch(`${API_BASE}/statistics`, { cache: "no-store" }),
                ]);
                if (cancelled) return;

                const historyData: History = await historyRes.json();
                const statsData: TodayStats = await statsRes.json();

                setHistory(historyData);
                setTodayStats(statsData);
                setBackendOnline(true);
            } catch {
                setBackendOnline(false);
            } finally {
                if (!cancelled) setLoading(false);
            }
        }

        fetchData();

        // Poll every 10 seconds for live updates
        const interval = setInterval(fetchData, 10000);
        return () => { cancelled = true; clearInterval(interval); };
    }, []);

    // ── Compute today's data ──
    const todayKey = toDateKey();

    const todayData = useMemo(() => {
        // Prefer history entry (has computed ergonomic_score), fallback to /statistics
        if (history[todayKey]) return history[todayKey];
        if (todayStats) {
            const total = todayStats.total_sitting_seconds;
            const states = todayStats.states;
            const good = states.GOOD ?? 0;
            return {
                total_sitting_seconds: total,
                states,
                ergonomic_score: total > 0 ? Math.round((good / total) * 100 * 10) / 10 : 0,
                breakdown: {
                    GOOD: total > 0 ? Math.round((states.GOOD / total) * 1000) / 10 : 0,
                    WARNING: total > 0 ? Math.round((states.WARNING / total) * 1000) / 10 : 0,
                    BAD: total > 0 ? Math.round((states.BAD / total) * 1000) / 10 : 0,
                    CRITICAL: total > 0 ? Math.round((states.CRITICAL / total) * 1000) / 10 : 0,
                },
            } as DayData;
        }
        return null;
    }, [history, todayStats, todayKey]);

    const ergScore = todayData?.ergonomic_score ?? 0;
    const totalSittingSec = todayData?.total_sitting_seconds ?? 0;
    const goodSittingSec = todayData?.states.GOOD ?? 0;

    // ── Today's breakdown for pie chart ──
    const todayBreakdown: PieSlice[] = useMemo(() => {
        if (!todayData || totalSittingSec === 0) return [
            { label: "Good", value: 0, color: "#4F7CFF", bg: "#EEF2FF" },
            { label: "Warning", value: 0, color: "#F59E0B", bg: "#FFFBEB" },
            { label: "Bad", value: 0, color: "#F97316", bg: "#FFF7ED" },
            { label: "Critical", value: 0, color: "#F43F5E", bg: "#FFF1F2" },
        ];

        const bd = todayData.breakdown;
        return [
            { label: "Good", value: bd.GOOD ?? 0, color: "#4F7CFF", bg: "#EEF2FF" },
            { label: "Warning", value: bd.WARNING ?? 0, color: "#F59E0B", bg: "#FFFBEB" },
            { label: "Bad", value: bd.BAD ?? 0, color: "#F97316", bg: "#FFF7ED" },
            { label: "Critical", value: bd.CRITICAL ?? 0, color: "#F43F5E", bg: "#FFF1F2" },
        ];
    }, [todayData, totalSittingSec]);

    // ── Daily trends (last 7 or 30 days) ──
    const dailyTrends: TrendPoint[] = useMemo(() => {
        const days = activeTab === "week" ? 7 : 30;
        const result: TrendPoint[] = [];

        for (let i = days - 1; i >= 0; i--) {
            const d = new Date();
            d.setDate(d.getDate() - i);
            const key = toDateKey(d);
            const day = history[key];

            if (day && day.total_sitting_seconds > 0) {
                const bd = day.breakdown;
                result.push({
                    day: getDayLabel(key),
                    good: bd.GOOD ?? 0,
                    bad: (bd.WARNING ?? 0) + (bd.BAD ?? 0),
                    critical: bd.CRITICAL ?? 0,
                });
            } else {
                result.push({ day: getDayLabel(key), good: 0, bad: 0, critical: 0 });
            }
        }
        return result;
    }, [history, activeTab]);

    // ── Daily logs (sorted newest first) ──
    const dailyLogs = useMemo(() => {
        return Object.entries(history)
            .filter(([, d]) => d.total_sitting_seconds > 0)
            .sort(([a], [b]) => (a > b ? -1 : 1))
            .slice(0, 14)
            .map(([dateKey, day]) => ({
                date: formatDateDisplay(dateKey),
                duration: formatDuration(day.total_sitting_seconds),
                score: Math.round(day.ergonomic_score),
                status: getStatusLabel(day.ergonomic_score),
                goodTime: formatDuration(day.states.GOOD),
                badTime: formatDuration((day.states.WARNING ?? 0) + (day.states.BAD ?? 0) + (day.states.CRITICAL ?? 0)),
            }));
    }, [history]);

    // ── Aggregate stats ──
    const aggregateStats = useMemo(() => {
        const entries = Object.entries(history).filter(([, d]) => d.total_sitting_seconds > 0);
        const totalDays = entries.length;
        const avgScore = totalDays > 0
            ? Math.round(entries.reduce((s, [, d]) => s + d.ergonomic_score, 0) / totalDays)
            : 0;
        const periodDays = activeTab === "week" ? 7 : 30;
        const now = new Date();
        const periodEntries = entries.filter(([k]) => {
            const d = new Date(k + "T00:00:00");
            const diff = Math.round((now.getTime() - d.getTime()) / 86400000);
            return diff < periodDays;
        });

        return {
            totalSessions: periodEntries.length,
            avgScore,
        };
    }, [history, activeTab]);

    // ── Trend improvement ──
    const trendImproving = useMemo(() => {
        const activeTrends = dailyTrends.filter(t => t.good > 0);
        if (activeTrends.length < 3) return null;
        const recent = activeTrends.slice(-3);
        const earlier = activeTrends.slice(0, 3);
        const recentBad = recent.reduce((s, t) => s + t.bad + t.critical, 0) / recent.length;
        const earlierBad = earlier.reduce((s, t) => s + t.bad + t.critical, 0) / earlier.length;
        return recentBad < earlierBad;
    }, [dailyTrends]);

    // ── Loading state ──
    if (loading) {
        return (
            <main className="min-h-screen p-6 md:p-10 flex items-center justify-center"
                style={{ background: "linear-gradient(145deg, #F0F4FF 0%, #FAF5FF 50%, #F0FDF4 100%)", fontFamily: "var(--font-jakarta, 'Plus Jakarta Sans', sans-serif)" }}>
                <div className="flex flex-col items-center gap-4">
                    <div className="w-10 h-10 border-3 border-indigo-200 border-t-indigo-500 rounded-full animate-spin" />
                    <p className="text-sm font-semibold text-slate-400">Loading analytics…</p>
                </div>
            </main>
        );
    }

    return (
        <main
            className="min-h-screen p-6 md:p-10"
            style={{
                background: "linear-gradient(145deg, #F0F4FF 0%, #FAF5FF 50%, #F0FDF4 100%)",
                fontFamily: "var(--font-jakarta, 'Plus Jakarta Sans', sans-serif)",
            }}
        >
            {/* ── Header ── */}
            <div className="mb-8 flex flex-col md:flex-row md:items-center md:justify-between gap-4">
                <div>
                    <Link
                        href="/"
                        className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-400 hover:text-indigo-500 transition mb-3"
                    >
                        ← Back to Dashboard
                    </Link>
                    <h1 className="text-4xl font-extrabold text-slate-900 tracking-tight leading-none">
                        Historical{" "}
                        <span
                            style={{
                                background: "linear-gradient(135deg, #4F7CFF 0%, #A855F7 100%)",
                                WebkitBackgroundClip: "text",
                                WebkitTextFillColor: "transparent",
                            }}
                        >
                            Analytics
                        </span>
                    </h1>
                    <p className="text-slate-500 mt-2 text-sm font-medium">
                        {backendOnline
                            ? "ภาพรวมพฤติกรรมการนั่งของคุณ · ข้อมูลจริงจาก Backend"
                            : "ภาพรวมพฤติกรรมการนั่งของคุณ · Backend ออฟไลน์"}
                    </p>
                </div>

                {/* Tab switcher */}
                <div className="flex items-center gap-1.5 bg-white rounded-xl p-1 border border-slate-200 shadow-sm self-start md:self-auto">
                    {(["week", "month"] as const).map((t) => (
                        <button
                            key={t}
                            onClick={() => setActiveTab(t)}
                            className={`px-5 py-2 rounded-lg text-sm font-semibold transition-all ${activeTab === t
                                ? "text-white shadow-sm"
                                : "text-slate-500 hover:text-slate-700"
                                }`}
                            style={
                                activeTab === t
                                    ? { background: "linear-gradient(135deg, #4F7CFF, #A855F7)" }
                                    : {}
                            }
                        >
                            {t === "week" ? "This Week" : "This Month"}
                        </button>
                    ))}
                </div>
            </div>

            {/* ── Backend offline banner ── */}
            {!backendOnline && (
                <div className="mb-6 p-4 rounded-2xl border border-amber-200 bg-amber-50 flex items-center gap-4">
                    <div className="w-10 h-10 rounded-xl bg-amber-100 text-amber-500 flex items-center justify-center flex-shrink-0">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round" className="w-5 h-5">
                            <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
                            <line x1="12" y1="9" x2="12" y2="13" /><line x1="12" y1="17" x2="12.01" y2="17" />
                        </svg>
                    </div>
                    <div>
                        <p className="text-sm font-extrabold text-amber-700">Backend Offline</p>
                        <p className="text-xs text-amber-500 mt-0.5">ไม่สามารถเชื่อมต่อกับ backend ที่ {API_BASE} — กรุณาเปิด backend ก่อน</p>
                    </div>
                </div>
            )}

            {/* ── Top Mini Stats ── */}
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 mb-6">
                <StatCard label="Total Sessions" value={`${aggregateStats.totalSessions}`} sub={activeTab === "week" ? "This week" : "This month"} accent="#4F7CFF" />
                <StatCard label="Good Posture" value={formatDuration(goodSittingSec)} sub="Today" accent="#22C55E" />
                <StatCard label="Total Sitting" value={formatDuration(totalSittingSec)} sub="Today" accent="#0F172A" />
                <StatCard label="Avg. Score" value={`${aggregateStats.avgScore}`} sub="All time" accent="#A855F7" />
            </div>

            {/* ── Top Row: Score + Breakdown ── */}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 mb-6">

                {/* Ergonomic Score */}
                <div className="bg-white rounded-3xl border border-slate-100 p-7 shadow-sm flex flex-col gap-5">
                    <div>
                        <p className="text-xs font-bold text-slate-400 uppercase tracking-widest">Daily Ergonomic Score</p>
                        <p className="text-slate-500 text-xs mt-0.5">คะแนนสุขภาพการนั่งวันนี้</p>
                    </div>
                    <div className="flex flex-col items-center py-2">
                        <ScoreGauge score={Math.round(ergScore)} />
                    </div>
                    <div className="space-y-3 pt-1 border-t border-slate-100">
                        <div className="flex justify-between items-center text-sm">
                            <span className="text-slate-500 font-medium">Good posture</span>
                            <span className="font-bold text-green-500">{formatDuration(goodSittingSec)}</span>
                        </div>
                        <div className="flex justify-between items-center text-sm">
                            <span className="text-slate-500 font-medium">Total sitting</span>
                            <span className="font-bold text-slate-700">{formatDuration(totalSittingSec)}</span>
                        </div>
                        <div className="w-full bg-slate-100 rounded-full h-2">
                            <div
                                className="h-2 rounded-full transition-all duration-700"
                                style={{
                                    width: `${Math.min(ergScore, 100)}%`,
                                    background: "linear-gradient(90deg, #4F7CFF, #A855F7)",
                                }}
                            />
                        </div>
                    </div>
                </div>

                {/* Daily Posture Breakdown */}
                <div className="lg:col-span-2 bg-white rounded-3xl border border-slate-100 p-7 shadow-sm">
                    <div className="flex items-start justify-between mb-6">
                        <div>
                            <h2 className="text-lg font-extrabold text-slate-900">Daily Posture Breakdown</h2>
                            <p className="text-slate-400 text-xs mt-0.5 font-medium">สัดส่วนเวลาการนั่งวันนี้</p>
                        </div>
                        <span className="text-xs font-bold bg-indigo-50 text-indigo-500 border border-indigo-200 px-3 py-1 rounded-full">
                            {backendOnline ? "Live" : "Offline"}
                        </span>
                    </div>
                    <PieChart data={todayBreakdown} />

                    {/* Summary chips */}
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mt-6">
                        {todayBreakdown.map((d) => (
                            <div
                                key={d.label}
                                className="rounded-2xl p-4 text-center border"
                                style={{ background: d.bg, borderColor: d.color + "30" }}
                            >
                                <p className="text-2xl font-extrabold" style={{ color: d.color }}>{d.value.toFixed(1)}%</p>
                                <p className="text-xs font-semibold mt-0.5" style={{ color: d.color + "aa" }}>{d.label}</p>
                            </div>
                        ))}
                    </div>
                </div>
            </div>

            {/* ── Daily Trends ── */}
            <div className="bg-white rounded-3xl border border-slate-100 p-7 shadow-sm mb-6">
                <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 mb-6">
                    <div>
                        <h2 className="text-lg font-extrabold text-slate-900">Daily Trends</h2>
                        <p className="text-slate-400 text-xs mt-0.5 font-medium">พัฒนาการการนั่งในแต่ละวัน (% ของเวลานั่งทั้งหมด)</p>
                    </div>
                    {trendImproving !== null && (
                        <div className={`inline-flex items-center gap-1.5 text-xs font-bold px-3 py-1.5 rounded-full border ${trendImproving
                            ? "text-emerald-600 bg-emerald-50 border-emerald-200"
                            : "text-amber-600 bg-amber-50 border-amber-200"
                            }`}>
                            <svg viewBox="0 0 12 12" className={`w-3 h-3 fill-current ${trendImproving ? "" : "rotate-180"}`}>
                                <path d="M6 1L10 8H2z" transform="rotate(180,6,6)" />
                            </svg>
                            {trendImproving ? "Bad posture improving" : "Bad posture increasing"}
                        </div>
                    )}
                </div>
                <LineChart data={dailyTrends} />
            </div>

            {/* ── Daily Logs ── */}
            <div className="bg-white rounded-3xl border border-slate-100 p-7 shadow-sm">
                <div className="flex items-center justify-between mb-6">
                    <div>
                        <h2 className="text-lg font-extrabold text-slate-900">Daily Summary</h2>
                        <p className="text-slate-400 text-xs mt-0.5 font-medium">บันทึกผลการนั่งรายวัน</p>
                    </div>
                    <span className="text-xs font-bold text-slate-400 bg-slate-50 border border-slate-200 px-3 py-1 rounded-full">
                        {dailyLogs.length} days
                    </span>
                </div>
                {dailyLogs.length === 0 ? (
                    <div className="flex flex-col items-center justify-center py-12 gap-3">
                        <div className="w-12 h-12 rounded-2xl bg-slate-100 flex items-center justify-center text-slate-300">
                            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-6 h-6">
                                <line x1="18" y1="20" x2="18" y2="10" /><line x1="12" y1="20" x2="12" y2="4" /><line x1="6" y1="20" x2="6" y2="14" />
                            </svg>
                        </div>
                        <p className="text-sm font-semibold text-slate-400">No daily records yet</p>
                        <p className="text-xs text-slate-300">Start using the posture monitor to build your history</p>
                    </div>
                ) : (
                    <div className="overflow-x-auto">
                        <table className="w-full text-sm">
                            <thead>
                                <tr>
                                    {["Date", "Duration", "Good Time", "Bad Time", "Score", "Status"].map((h) => (
                                        <th key={h} className="text-left pb-3 text-xs font-bold text-slate-400 uppercase tracking-wider pr-4">
                                            {h}
                                        </th>
                                    ))}
                                </tr>
                            </thead>
                            <tbody>
                                {dailyLogs.map((log, i) => (
                                    <tr
                                        key={i}
                                        className="border-t border-slate-50 hover:bg-slate-50/70 transition-colors"
                                    >
                                        <td className="py-3.5 pr-4 text-slate-600 font-medium text-sm">{log.date}</td>
                                        <td className="py-3.5 pr-4 font-bold text-slate-800 text-sm">{log.duration}</td>
                                        <td className="py-3.5 pr-4 text-emerald-500 font-semibold text-sm">{log.goodTime}</td>
                                        <td className="py-3.5 pr-4 text-amber-500 font-semibold text-sm">{log.badTime}</td>
                                        <td className="py-3.5 pr-4">
                                            <div className="flex items-center gap-2">
                                                <div className="w-20 bg-slate-100 rounded-full h-1.5">
                                                    <div
                                                        className="h-1.5 rounded-full"
                                                        style={{ width: `${log.score}%`, background: scoreColor(log.score) }}
                                                    />
                                                </div>
                                                <span className="font-extrabold text-xs" style={{ color: scoreColor(log.score) }}>
                                                    {log.score}
                                                </span>
                                            </div>
                                        </td>
                                        <td className="py-3.5">
                                            <StatusBadge status={log.status} />
                                        </td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                )}
            </div>

            {/* Footer */}
            <p className="text-center text-xs text-slate-400 mt-8 font-medium">
                {backendOnline
                    ? "OhO Posture Monitor · Live data from backend"
                    : "OhO Posture Monitor · Backend offline — no data available"}
            </p>
        </main>
    );
}
