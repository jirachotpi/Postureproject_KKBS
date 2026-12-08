"use client";
import { useState, useEffect, useMemo } from "react";

const API_BASE = "http://localhost:8000";

// ─── Types ────────────────────────────────────────────────────────────────────
interface DayData {
    total_sitting_seconds: number;
    states: { GOOD: number; WARNING: number; BAD: number; CRITICAL: number };
    ergonomic_score: number;
    breakdown: Record<string, number>;
}
type History = Record<string, DayData>; // keyed by "YYYY-MM-DD"

// ─── Mock History (used when backend is offline) ───────────────────────────────
function generateMockHistory(): History {
    const result: History = {};
    const scores = [82, 78, 91, 65, 88, 74, 95, 51, 83, 79, 88, 92, 85, 70];
    for (let i = 0; i < scores.length; i++) {
        const d = new Date(2026, 2, 9 - i); // count back from today
        const key = d.toISOString().slice(0, 10);
        const total = 25000;
        const good = (scores[i] / 100) * total;
        const bad = total - good;
        result[key] = {
            total_sitting_seconds: total,
            states: { GOOD: good, WARNING: bad * 0.4, BAD: bad * 0.4, CRITICAL: i === 5 || i === 13 ? bad * 0.2 : 0 },
            ergonomic_score: scores[i],
            breakdown: { GOOD: scores[i], WARNING: 10, BAD: 10, CRITICAL: i === 5 || i === 13 ? 10 : 0 },
        };
    }
    return result;
}

// ─── Streak engine ────────────────────────────────────────────────────────────
function computeStats(history: History) {
    const sorted = Object.entries(history)
        .sort(([a], [b]) => (a > b ? -1 : 1)); // newest first

    let currentStreak = 0;
    let bestStreak = 0;
    let tempStreak = 0;
    let prevDate: Date | null = null;
    let totalDays = sorted.length;
    let activeDays = sorted.filter(([, d]) => d.total_sitting_seconds > 0).length;
    let perfectDays = sorted.filter(([, d]) => d.ergonomic_score >= 95).length;
    let criticalFreeDays = 0;
    let criticalFreeStreak = 0;
    let bestCritFreeStreak = 0;

    // Process newest → oldest for current streak
    for (let i = 0; i < sorted.length; i++) {
        const [dateKey, day] = sorted[i];
        if (day.total_sitting_seconds === 0) break;

        const date = new Date(dateKey);
        if (prevDate === null) {
            // First day — must be today or yesterday to count
            const today = new Date(); today.setHours(0, 0, 0, 0);
            const diff = Math.round((today.getTime() - date.getTime()) / 86400000);
            if (diff > 1) break; // gap before today
            currentStreak = 1;
        } else {
            const diff = Math.round((prevDate.getTime() - date.getTime()) / 86400000);
            if (diff === 1) currentStreak++;
            else break;
        }
        prevDate = date;
    }

    // Process all days for best streak, crit-free streak
    prevDate = null;
    for (const [dateKey, day] of [...sorted].reverse()) {
        if (day.total_sitting_seconds === 0) { tempStreak = 0; criticalFreeStreak = 0; prevDate = null; continue; }
        const date = new Date(dateKey);
        if (prevDate !== null) {
            const diff = Math.round((date.getTime() - prevDate.getTime()) / 86400000);
            if (diff === 1) {
                tempStreak++;
                if (day.states.CRITICAL === 0) criticalFreeStreak++;
                else criticalFreeStreak = 0;
            } else {
                tempStreak = 1;
                criticalFreeStreak = day.states.CRITICAL === 0 ? 1 : 0;
            }
        } else {
            tempStreak = 1;
            criticalFreeStreak = day.states.CRITICAL === 0 ? 1 : 0;
        }
        bestStreak = Math.max(bestStreak, tempStreak);
        bestCritFreeStreak = Math.max(bestCritFreeStreak, criticalFreeStreak);
        prevDate = date;
    }

    // Critical-free total
    criticalFreeDays = sorted.filter(([, d]) => d.states.CRITICAL === 0 && d.total_sitting_seconds > 0).length;
    const avgScore = totalDays > 0
        ? Math.round(sorted.reduce((s, [, d]) => s + d.ergonomic_score, 0) / totalDays) : 0;

    return { currentStreak, bestStreak, totalDays: activeDays, perfectDays, criticalFreeDays, bestCritFreeStreak, avgScore };
}

// ─── Badge Definitions ────────────────────────────────────────────────────────
type BadgeTier = "bronze" | "silver" | "gold" | "platinum";

interface BadgeDef {
    id: string;
    title: string;
    desc: string;
    requirement: string;
    tier: BadgeTier;
    category: "streak" | "quality" | "consistency";
    check: (s: ReturnType<typeof computeStats>) => boolean;
    progress?: (s: ReturnType<typeof computeStats>) => { current: number; max: number };
}

const BADGES: BadgeDef[] = [
    // ── Streak badges ──
    {
        id: "streak_1", title: "First Step", desc: "Begin your posture journey",
        requirement: "Log 1 active day", tier: "bronze", category: "streak",
        check: s => s.totalDays >= 1,
        progress: s => ({ current: Math.min(s.totalDays, 1), max: 1 }),
    },
    {
        id: "streak_3", title: "On a Roll", desc: "3 consecutive days with posture data",
        requirement: "3-day streak", tier: "bronze", category: "streak",
        check: s => s.bestStreak >= 3,
        progress: s => ({ current: Math.min(s.bestStreak, 3), max: 3 }),
    },
    {
        id: "streak_7", title: "Week Warrior", desc: "A full week of tracked posture",
        requirement: "7-day streak", tier: "silver", category: "streak",
        check: s => s.bestStreak >= 7,
        progress: s => ({ current: Math.min(s.bestStreak, 7), max: 7 }),
    },
    {
        id: "streak_14", title: "Fortnight", desc: "Two solid weeks of dedication",
        requirement: "14-day streak", tier: "silver", category: "streak",
        check: s => s.bestStreak >= 14,
        progress: s => ({ current: Math.min(s.bestStreak, 14), max: 14 }),
    },
    {
        id: "streak_30", title: "Month Master", desc: "30-day unbroken posture streak",
        requirement: "30-day streak", tier: "gold", category: "streak",
        check: s => s.bestStreak >= 30,
        progress: s => ({ current: Math.min(s.bestStreak, 30), max: 30 }),
    },
    {
        id: "streak_100", title: "Century", desc: "An extraordinary 100-day achievement",
        requirement: "100-day streak", tier: "platinum", category: "streak",
        check: s => s.bestStreak >= 100,
        progress: s => ({ current: Math.min(s.bestStreak, 100), max: 100 }),
    },
    // ── Quality badges ──
    {
        id: "no_critical_3", title: "Mindful Sitter", desc: "3 days without any CRITICAL posture",
        requirement: "3 consecutive critical-free days", tier: "bronze", category: "quality",
        check: s => s.bestCritFreeStreak >= 3,
        progress: s => ({ current: Math.min(s.bestCritFreeStreak, 3), max: 3 }),
    },
    {
        id: "no_critical_7", title: "Posture Guardian", desc: "A full week without a single CRITICAL session",
        requirement: "7 consecutive critical-free days", tier: "silver", category: "quality",
        check: s => s.bestCritFreeStreak >= 7,
        progress: s => ({ current: Math.min(s.bestCritFreeStreak, 7), max: 7 }),
    },
    {
        id: "perfect_day", title: "Perfect Form", desc: "An exceptional day of posture awareness",
        requirement: "Ergonomic score ≥ 95 on any day", tier: "gold", category: "quality",
        check: s => s.perfectDays >= 1,
        progress: s => ({ current: Math.min(s.perfectDays, 1), max: 1 }),
    },
    {
        id: "avg_score_80", title: "Consistent Excellence", desc: "Maintaining high average ergonomic score",
        requirement: "Average score ≥ 80 across all sessions", tier: "gold", category: "quality",
        check: s => s.avgScore >= 80,
        progress: s => ({ current: Math.min(s.avgScore, 80), max: 80 }),
    },
    // ── Consistency badges ──
    {
        id: "days_7", title: "Regular", desc: "Tracked posture for 7 total days",
        requirement: "7 active days (any)", tier: "bronze", category: "consistency",
        check: s => s.totalDays >= 7,
        progress: s => ({ current: Math.min(s.totalDays, 7), max: 7 }),
    },
    {
        id: "days_30", title: "Committed", desc: "30 total days of monitoring",
        requirement: "30 active days (any)", tier: "silver", category: "consistency",
        check: s => s.totalDays >= 30,
        progress: s => ({ current: Math.min(s.totalDays, 30), max: 30 }),
    },
    {
        id: "no_critical_total_14", title: "Discipline", desc: "Most of your days are CRITICAL-free",
        requirement: "14 total critical-free days", tier: "gold", category: "consistency",
        check: s => s.criticalFreeDays >= 14,
        progress: s => ({ current: Math.min(s.criticalFreeDays, 14), max: 14 }),
    },
];

// ─── Tier styles ─────────────────────────────────────────────────────────────
const TIER: Record<BadgeTier, { label: string; accent: string; border: string; bg: string; ring: string }> = {
    bronze: { label: "Bronze", accent: "#B45309", border: "#FDE68A", bg: "#FFFBEB", ring: "#F59E0B" },
    silver: { label: "Silver", accent: "#475569", border: "#CBD5E1", bg: "#F8FAFC", ring: "#94A3B8" },
    gold: { label: "Gold", accent: "#92400E", border: "#FCD34D", bg: "#FEFCE8", ring: "#EAB308" },
    platinum: { label: "Platinum", accent: "#4F46E5", border: "#C7D2FE", bg: "#EEF2FF", ring: "#6366F1" },
};

// ─── SVG Badge Icons ─────────────────────────────────────────────────────────
const BadgeIcons: Record<string, React.ReactNode> = {
    streak: (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-6 h-6">
            <path d="M6 9H4.5a2.5 2.5 0 0 1 0-5H6" /><path d="M18 9h1.5a2.5 2.5 0 0 0 0-5H18" />
            <path d="M4 22h16" /><path d="M10 14.66V17c0 .55-.47.98-.97 1.21C7.85 18.75 7 20.24 7 22" />
            <path d="M14 14.66V17c0 .55.47.98.97 1.21C16.15 18.75 17 20.24 17 22" />
            <path d="M18 2H6v7a6 6 0 0 0 12 0V2z" />
        </svg>
    ),
    quality: (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-6 h-6">
            <polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2" />
        </svg>
    ),
    consistency: (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-6 h-6">
            <polyline points="22 12 18 12 15 21 9 3 6 12 2 12" />
        </svg>
    ),
};

// ─── Badge Card ───────────────────────────────────────────────────────────────
function BadgeCard({ badge, unlocked, stats }: { badge: BadgeDef; unlocked: boolean; stats: ReturnType<typeof computeStats> }) {
    const tier = TIER[badge.tier];
    const prog = badge.progress?.(stats);
    const pct = prog ? Math.round((prog.current / prog.max) * 100) : (unlocked ? 100 : 0);

    return (
        <div className={`relative bg-white rounded-2xl border shadow-sm p-5 transition-all hover:shadow-md ${unlocked ? "" : "opacity-60"}`}
            style={{ borderColor: unlocked ? tier.border : "#E2E8F0" }}>

            {/* Tier ribbon */}
            <div className="absolute top-3 right-3">
                <span className="text-xs font-extrabold px-2 py-0.5 rounded-full border"
                    style={{ color: tier.accent, borderColor: tier.border, background: tier.bg }}>
                    {tier.label}
                </span>
            </div>

            {/* Icon & title */}
            <div className="flex items-start gap-4 mb-4">
                <div className="w-12 h-12 rounded-2xl flex items-center justify-center flex-shrink-0 transition-all"
                    style={unlocked
                        ? { background: tier.bg, color: tier.ring, boxShadow: `0 0 0 3px ${tier.border}` }
                        : { background: "#F8FAFC", color: "#CBD5E1" }}>
                    {BadgeIcons[badge.category]}
                </div>
                <div className="pt-0.5 pr-14">
                    <h3 className="font-extrabold text-slate-900 text-sm leading-tight">{badge.title}</h3>
                    <p className="text-xs text-slate-400 mt-1 leading-relaxed">{badge.desc}</p>
                </div>
            </div>

            {/* Progress */}
            <div className="space-y-1.5">
                <div className="flex justify-between items-center">
                    <p className="text-xs font-semibold text-slate-400">{badge.requirement}</p>
                    <span className="text-xs font-extrabold tabular-nums" style={{ color: unlocked ? tier.ring : "#94A3B8" }}>
                        {prog ? `${prog.current}/${prog.max}` : (unlocked ? "Done" : "—")}
                    </span>
                </div>
                <div className="h-1.5 bg-slate-100 rounded-full overflow-hidden">
                    <div className="h-1.5 rounded-full transition-all duration-700"
                        style={{
                            width: `${pct}%`,
                            background: unlocked
                                ? `linear-gradient(90deg, ${tier.ring}, ${tier.ring}cc)`
                                : "linear-gradient(90deg,#CBD5E1,#E2E8F0)"
                        }} />
                </div>
            </div>

            {/* Unlocked checkmark */}
            {unlocked && (
                <div className="absolute bottom-3 right-3 w-5 h-5 rounded-full flex items-center justify-center"
                    style={{ background: tier.ring + "22", color: tier.ring }}>
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={3} strokeLinecap="round" strokeLinejoin="round" className="w-3 h-3">
                        <polyline points="20 6 9 17 4 12" />
                    </svg>
                </div>
            )}
        </div>
    );
}

// ─── Streak Calendar ─────────────────────────────────────────────────────────
function StreakCalendar({ history }: { history: History }) {
    const cells = useMemo(() => {
        const result = [];
        for (let i = 27; i >= 0; i--) {
            const d = new Date(2026, 2, 9 - i);
            const key = d.toISOString().slice(0, 10);
            const day = history[key];
            const score = day?.ergonomic_score ?? 0;
            result.push({ key, score, has: !!day && day.total_sitting_seconds > 0 });
        }
        return result;
    }, [history]);

    const getColor = (score: number, has: boolean) => {
        if (!has) return "#F1F5F9";
        if (score >= 90) return "#22C55E";
        if (score >= 75) return "#4F7CFF";
        if (score >= 60) return "#F59E0B";
        return "#F43F5E";
    };

    return (
        <div>
            <div className="flex flex-wrap gap-1.5">
                {cells.map(c => (
                    <div key={c.key} title={`${c.key}${c.has ? ` — Score: ${c.score}` : " — No data"}`}
                        className="w-7 h-7 rounded-lg flex items-center justify-center transition-all hover:scale-110 cursor-default"
                        style={{ background: getColor(c.score, c.has) }}>
                    </div>
                ))}
            </div>
            <div className="flex items-center gap-4 mt-3">
                {[{ color: "#22C55E", label: "Excellent (≥90)" }, { color: "#4F7CFF", label: "Good (75–89)" },
                { color: "#F59E0B", label: "Fair (60–74)" }, { color: "#F43F5E", label: "Poor (<60)" },
                { color: "#F1F5F9", label: "No data" }].map(l => (
                    <div key={l.label} className="flex items-center gap-1.5">
                        <div className="w-3 h-3 rounded-sm" style={{ background: l.color }} />
                        <span className="text-xs text-slate-400 font-medium">{l.label}</span>
                    </div>
                ))}
            </div>
        </div>
    );
}

// ─── Main Page ────────────────────────────────────────────────────────────────
export default function AchievementsPage() {
    const [history, setHistory] = useState<History>(generateMockHistory());
    const [backendOnline, setBackendOnline] = useState(false);
    const [filter, setFilter] = useState<"all" | "streak" | "quality" | "consistency">("all");

    useEffect(() => {
        fetch(`${API_BASE}/history`)
            .then(r => r.json())
            .then((data: History) => { setHistory(data); setBackendOnline(true); })
            .catch(() => setBackendOnline(false));
    }, []);

    const stats = useMemo(() => computeStats(history), [history]);
    const badges = useMemo(() => BADGES.map(b => ({ ...b, unlocked: b.check(stats) })), [stats]);
    const unlockedCount = badges.filter(b => b.unlocked).length;

    const filtered = filter === "all" ? badges : badges.filter(b => b.category === filter);
    const categories = [
        { key: "all", label: "All" },
        { key: "streak", label: "Streaks" },
        { key: "quality", label: "Quality" },
        { key: "consistency", label: "Consistency" },
    ] as const;

    return (
        <main className="min-h-screen p-4 sm:p-6 md:p-8"
            style={{ background: "linear-gradient(145deg,#F0F4FF 0%,#FAF5FF 50%,#F0FDF4 100%)", fontFamily: "var(--font-jakarta,'Plus Jakarta Sans',sans-serif)" }}>

            {/* ── Header ── */}
            <div className="mb-7">
                <h1 className="text-3xl sm:text-4xl font-extrabold text-slate-900 tracking-tight leading-none">
                    Streaks &{" "}
                    <span style={{ background: "linear-gradient(135deg,#F59E0B,#EF4444)", WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent" }}>
                        Achievements
                    </span>
                </h1>
                <p className="text-slate-400 mt-2 text-sm font-medium">
                    {backendOnline ? "Showing live data from backend" : "Showing demo data — start backend to load real history"}
                </p>
            </div>

            {/* ── Hero Stats ── */}
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-6">
                {[
                    {
                        label: "Current Streak",
                        value: `${stats.currentStreak}d`,
                        sub: "consecutive days",
                        accent: "#F59E0B",
                        bg: "#FFFBEB",
                        icon: (
                            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-5 h-5">
                                <path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z" />
                            </svg>
                        ),
                    },
                    {
                        label: "Best Streak",
                        value: `${stats.bestStreak}d`,
                        sub: "personal record",
                        accent: "#4F7CFF",
                        bg: "#EEF2FF",
                        icon: (
                            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-5 h-5">
                                <polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2" />
                            </svg>
                        ),
                    },
                    {
                        label: "Badges Earned",
                        value: `${unlockedCount}/${BADGES.length}`,
                        sub: "achievements",
                        accent: "#A855F7",
                        bg: "#F5F3FF",
                        icon: (
                            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-5 h-5">
                                <circle cx="12" cy="8" r="6" /><path d="M15.477 12.89 17 22l-5-3-5 3 1.523-9.11" />
                            </svg>
                        ),
                    },
                    {
                        label: "Avg. Score",
                        value: `${stats.avgScore}`,
                        sub: "across all days",
                        accent: "#10B981",
                        bg: "#F0FDF4",
                        icon: (
                            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-5 h-5">
                                <polyline points="22 12 18 12 15 21 9 3 6 12 2 12" />
                            </svg>
                        ),
                    },
                ].map(s => (
                    <div key={s.label} className="bg-white rounded-2xl border border-slate-100 shadow-sm p-5 flex items-center gap-4">
                        <div className="w-10 h-10 rounded-xl flex items-center justify-center flex-shrink-0"
                            style={{ background: s.bg, color: s.accent }}>
                            {s.icon}
                        </div>
                        <div className="min-w-0">
                            <p className="text-xs font-semibold text-slate-400 uppercase tracking-widest truncate">{s.label}</p>
                            <p className="text-2xl font-extrabold text-slate-900 leading-none mt-0.5">{s.value}</p>
                            <p className="text-xs text-slate-400 mt-0.5">{s.sub}</p>
                        </div>
                    </div>
                ))}
            </div>

            {/* ── Streak calendar ── */}
            <div className="bg-white rounded-3xl border border-slate-100 shadow-sm p-6 mb-6">
                <div className="flex items-center justify-between mb-4">
                    <div>
                        <h2 className="font-extrabold text-slate-900 text-base">Posture Calendar</h2>
                        <p className="text-xs text-slate-400 mt-0.5 font-medium">Last 28 days — colour indicates ergonomic score</p>
                    </div>
                    <div className="flex items-center gap-2 text-xs font-bold px-3 py-1.5 rounded-full"
                        style={{ background: "#FFF7ED", color: "#F59E0B" }}>
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2.5} strokeLinecap="round" strokeLinejoin="round" className="w-3.5 h-3.5">
                            <path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z" />
                        </svg>
                        {stats.currentStreak} day streak
                    </div>
                </div>
                <StreakCalendar history={history} />
            </div>

            {/* ── Badge filter + grid ── */}
            <div className="bg-white rounded-3xl border border-slate-100 shadow-sm p-6">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-6">
                    <div>
                        <h2 className="font-extrabold text-slate-900 text-base">Badges</h2>
                        <p className="text-xs text-slate-400 mt-0.5 font-medium">{unlockedCount} of {BADGES.length} unlocked</p>
                    </div>

                    {/* Filter tabs */}
                    <div className="flex gap-2 flex-wrap">
                        {categories.map(c => (
                            <button key={c.key} onClick={() => setFilter(c.key)}
                                className="px-4 py-1.5 rounded-full text-xs font-bold transition-all border"
                                style={filter === c.key
                                    ? { background: "linear-gradient(135deg,#4F7CFF,#A855F7)", color: "white", borderColor: "transparent" }
                                    : { background: "white", color: "#64748B", borderColor: "#E2E8F0" }}>
                                {c.label}
                            </button>
                        ))}
                    </div>
                </div>

                {/* Unlocked first */}
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
                    {[...filtered].sort((a, b) => (b.unlocked ? 1 : 0) - (a.unlocked ? 1 : 0))
                        .map(badge => (
                            <BadgeCard key={badge.id} badge={badge} unlocked={badge.unlocked} stats={stats} />
                        ))
                    }
                </div>
            </div>

            <p className="text-center text-xs text-slate-300 mt-8 font-medium">
                ErgoSide Posture Monitor · Achievements computed from your session history
            </p>
        </main>
    );
}
