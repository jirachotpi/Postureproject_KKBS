"use client";
import { useState, useEffect, useMemo } from "react";

import { API_LABEL, getJson, isHistory, isTodayStats, toDateKey } from "../lib/api";
import { formatDuration, useI18n, type Lang, type Text } from "../lib/i18n";
import { Badge, Banner, Card, CardHeader, EmptyState, PageHeader, ProgressBar, Segmented, Spinner, StatTile, TONE } from "../components/ui";
import { IconAlert, IconChart, IconCheck, IconClock, IconStar, IconTrendDown, IconTrendUp } from "../components/icons";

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
function getDayLabel(dateStr: string, locale: string): string {
    const d = new Date(dateStr + "T00:00:00");
    return d.toLocaleDateString(locale, { weekday: "short" });
}

function formatDateDisplay(dateStr: string, locale: string): string {
    const d = new Date(dateStr + "T00:00:00");
    return d.toLocaleDateString(locale, { month: "short", day: "numeric", year: "numeric" });
}

/** A day's grade from its ergonomic score */
function dayStatus(score: number): { label: Text; color: string } {
    if (score >= 75) return { label: { en: "Good", th: "ดี" }, color: TONE.good };
    if (score >= 50) return { label: { en: "Fair", th: "พอใช้" }, color: TONE.warn };
    return { label: { en: "Poor", th: "ต้องปรับปรุง" }, color: TONE.crit };
}

function scoreColor(s: number) {
    return s >= 75 ? TONE.good : s >= 50 ? TONE.warn : TONE.crit;
}

const dur = (seconds: number, lang: Lang) => formatDuration(seconds, lang);

// ─── Donut Chart ──────────────────────────────────────────────────────────────
interface PieSlice { key: string; label: string; value: number; color: string }

function DonutChart({ data }: { data: PieSlice[] }) {
    const { t } = useI18n();
    const total = data.reduce((s, d) => s + d.value, 0);
    const cx = 80, cy = 80, r = 64, innerR = 46;

    function polar(angle: number, radius: number) {
        const rad = ((angle - 90) * Math.PI) / 180;
        return { x: cx + radius * Math.cos(rad), y: cy + radius * Math.sin(rad) };
    }
    function arc(start: number, end: number) {
        // A full 360° arc collapses to nothing, so stop just short of it
        const e0 = end - start >= 360 ? start + 359.99 : end;
        const s = polar(start, r), e = polar(e0, r);
        const si = polar(start, innerR), ei = polar(e0, innerR);
        const lg = e0 - start > 180 ? 1 : 0;
        return `M${s.x} ${s.y} A${r} ${r} 0 ${lg} 1 ${e.x} ${e.y} L${ei.x} ${ei.y} A${innerR} ${innerR} 0 ${lg} 0 ${si.x} ${si.y}Z`;
    }

    const visible = data.filter(d => d.value > 0);
    const slices = visible.map((d, i) => {
        const before = visible.slice(0, i).reduce((s, v) => s + v.value, 0);
        return { ...d, startAngle: (before / total) * 360, endAngle: ((before + d.value) / total) * 360 };
    });
    const good = data.find(d => d.key === "GOOD")?.value ?? 0;

    return (
        <div className="flex flex-col items-center gap-6 sm:flex-row sm:items-center">
            <svg viewBox="0 0 160 160" className="h-40 w-40 shrink-0" role="img"
                aria-label={total === 0 ? t("No posture data today", "วันนี้ยังไม่มีข้อมูลท่านั่ง") : data.map(d => `${d.label} ${d.value.toFixed(1)}%`).join(", ")}>
                <circle cx={cx} cy={cy} r={(r + innerR) / 2} fill="none" stroke={TONE.grid} strokeWidth={r - innerR} />
                {slices.map((s) => (
                    <path key={s.key} d={arc(s.startAngle, s.endAngle)} fill={s.color} stroke={TONE.surface} strokeWidth={1.5} />
                ))}
                <text x={cx} y={cy + 2} textAnchor="middle" fill={TONE.fg} fontSize={24} fontWeight={600}
                    style={{ fontFamily: "var(--font-mono)" }}>{total === 0 ? "—" : `${Math.round(good)}%`}</text>
                <text x={cx} y={cy + 20} textAnchor="middle" fill={TONE.idle} fontSize={9} letterSpacing={1.2}>{t("GOOD POSTURE", "ท่าดี")}</text>
            </svg>
            <ul className="w-full flex-1 space-y-3.5">
                {data.map((d) => (
                    <li key={d.key}>
                        <div className="mb-1.5 flex items-center justify-between text-sm">
                            <span className="flex items-center gap-2 text-muted">
                                <span className="h-2 w-2 rounded-full" style={{ background: d.color }} aria-hidden="true" />
                                {d.label}
                            </span>
                            <span className="font-mono text-fg tabular-nums">{d.value.toFixed(1)}%</span>
                        </div>
                        <ProgressBar value={d.value} color={d.color} label={t(`${d.label} share of sitting time`, `สัดส่วนเวลา${d.label}`)} />
                    </li>
                ))}
            </ul>
        </div>
    );
}

// ─── Line Chart ───────────────────────────────────────────────────────────────
interface TrendPoint { day: string; good: number; bad: number; critical: number }

const SERIES: { key: "good" | "bad" | "critical"; color: string; label: Text; dash?: string }[] = [
    { key: "good", color: TONE.good, label: { en: "Good", th: "ท่าดี" } },
    { key: "bad", color: TONE.warn, label: { en: "Warning + Bad", th: "เริ่มผิดท่า + ผิดท่า" }, dash: "6 4" },
    { key: "critical", color: TONE.crit, label: { en: "Critical", th: "ผิดท่ามาก" }, dash: "2 4" },
];

function LineChart({ data }: { data: TrendPoint[] }) {
    const { t, pick } = useI18n();
    if (data.every(d => d.good + d.bad + d.critical === 0)) {
        return <EmptyState icon={<IconChart className="h-5 w-5" />} title={t("No historical data yet", "ยังไม่มีข้อมูลย้อนหลัง")}
            body={t("Each day you use the monitor adds a point to this chart.", "ทุกวันที่ใช้งานจะเพิ่มจุดในกราฟนี้หนึ่งจุด")} />;
    }

    const W = 640, H = 220, padL = 36, padR = 12, padT = 12, padB = 28;
    const cW = W - padL - padR, cH = H - padT - padB;
    const n = data.length;
    const xi = (i: number) => padL + (n > 1 ? (i / (n - 1)) * cW : cW / 2);
    const yi = (v: number) => padT + cH - (v / 100) * cH;
    const pts = (key: "good" | "bad" | "critical") => data.map((d, i) => `${xi(i)},${yi(d[key])}`).join(" ");
    const showLabel = (i: number) => n <= 10 || i % 5 === 0 || i === n - 1;
    const goodArea = `M${xi(0)},${yi(data[0].good)} ` + data.map((d, i) => `L${xi(i)},${yi(d.good)}`).join(" ")
        + ` L${xi(n - 1)},${padT + cH} L${xi(0)},${padT + cH} Z`;

    return (
        <div>
            <svg viewBox={`0 0 ${W} ${H}`} className="w-full overflow-visible" role="img"
                aria-label={t(`Share of sitting time per day for the last ${n} days`, `สัดส่วนเวลานั่งในแต่ละวัน ${n} วันล่าสุด`)}>
                <defs>
                    <linearGradient id="goodFill" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%" stopColor={TONE.good} stopOpacity={0.22} />
                        <stop offset="100%" stopColor={TONE.good} stopOpacity={0} />
                    </linearGradient>
                </defs>
                {[0, 25, 50, 75, 100].map((v) => (
                    <g key={v}>
                        <line x1={padL} y1={yi(v)} x2={W - padR} y2={yi(v)} stroke={TONE.grid} strokeWidth={1} />
                        <text x={padL - 8} y={yi(v) + 3.5} textAnchor="end" fill={TONE.idle} fontSize={10}
                            style={{ fontFamily: "var(--font-mono)" }}>{v}%</text>
                    </g>
                ))}
                <path d={goodArea} fill="url(#goodFill)" />
                {SERIES.map((l) => (
                    <polyline key={l.key} points={pts(l.key)} fill="none" stroke={l.color} strokeWidth={2}
                        strokeDasharray={l.dash} strokeLinejoin="round" strokeLinecap="round" />
                ))}
                {n <= 10 && SERIES.map((l) => (
                    <g key={`dots-${l.key}`}>
                        {data.map((d, i) => (
                            <circle key={i} cx={xi(i)} cy={yi(d[l.key])} r={3.5} fill={TONE.surface} stroke={l.color} strokeWidth={2}>
                                <title>{`${d.day} · ${pick(l.label)}: ${d[l.key].toFixed(1)}%`}</title>
                            </circle>
                        ))}
                    </g>
                ))}
                {data.map((d, i) => showLabel(i) && (
                    <text key={i} x={xi(i)} y={H - 6} textAnchor="middle" fill={TONE.idle} fontSize={10}>{d.day}</text>
                ))}
            </svg>
            <div className="mt-4 flex flex-wrap justify-center gap-x-5 gap-y-2">
                {SERIES.map((l) => (
                    <span key={l.key} className="flex items-center gap-2 text-xs text-muted">
                        <svg width="20" height="4" aria-hidden="true">
                            <line x1="0" y1="2" x2="20" y2="2" stroke={l.color} strokeWidth={2} strokeDasharray={l.dash} />
                        </svg>
                        {pick(l.label)}
                    </span>
                ))}
            </div>
        </div>
    );
}

// ─── Score Gauge ──────────────────────────────────────────────────────────────
function ScoreGauge({ score, empty }: { score: number; empty?: boolean }) {
    const { t } = useI18n();
    const r = 54;
    const circ = Math.PI * r;
    const progress = empty ? 0 : (score / 100) * circ;
    // No sitting time yet is not a "Poor" day
    const color = empty ? TONE.idle : scoreColor(score);
    const grade = empty ? t("No data yet", "ยังไม่มีข้อมูล")
        : score >= 75 ? t("Excellent", "ดีมาก") : score >= 50 ? t("Fair", "พอใช้") : t("Poor", "ต้องปรับปรุง");

    return (
        <div className="flex flex-col items-center">
            <svg viewBox="0 0 144 84" className="w-full max-w-[200px]" role="img" aria-label={t(`Ergonomic score ${score} out of 100, ${grade}`, `คะแนนการนั่ง ${score} จาก 100 ${grade}`)}>
                <path d="M 16 72 A 54 54 0 0 1 128 72" fill="none" stroke={TONE.grid} strokeWidth={12} strokeLinecap="round" />
                <path d="M 16 72 A 54 54 0 0 1 128 72" fill="none" stroke={color} strokeWidth={12} strokeLinecap="round"
                    strokeDasharray={`${progress} ${circ}`} strokeOpacity={progress < 1 ? 0 : 1} />
                <text x={72} y={62} textAnchor="middle" fill={TONE.fg} fontSize={28} fontWeight={600}
                    style={{ fontFamily: "var(--font-mono)" }}>{empty ? "—" : score}</text>
                <text x={72} y={78} textAnchor="middle" fill={TONE.idle} fontSize={9} letterSpacing={1.2}>/ 100</text>
            </svg>
            <span className="mt-1 text-sm font-medium" style={{ color }}>{grade}</span>
        </div>
    );
}

// ─── Main Page ────────────────────────────────────────────────────────────────
export default function AnalyticsPage() {
    const { lang, t, locale } = useI18n();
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
                const [historyData, statsData] = await Promise.all([
                    getJson<History>("/history", isHistory),
                    getJson<TodayStats>("/statistics", isTodayStats),
                ]);
                if (cancelled) return;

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

    // ── Today's breakdown for the donut ──
    const todayBreakdown: PieSlice[] = useMemo(() => {
        const bd = todayData && totalSittingSec > 0 ? todayData.breakdown : {};
        return [
            { key: "GOOD", label: t("Good", "ท่าดี"), value: bd.GOOD ?? 0, color: TONE.good },
            { key: "WARNING", label: t("Warning", "เริ่มผิดท่า"), value: bd.WARNING ?? 0, color: TONE.warn },
            { key: "BAD", label: t("Bad", "ผิดท่า"), value: bd.BAD ?? 0, color: TONE.bad },
            { key: "CRITICAL", label: t("Critical", "ผิดท่ามาก"), value: bd.CRITICAL ?? 0, color: TONE.crit },
        ];
    }, [todayData, totalSittingSec, t]);

    // ── Daily trends (last 7 or 30 days) ──
    const dailyTrends: TrendPoint[] = useMemo(() => {
        const days = activeTab === "week" ? 7 : 30;
        const result: TrendPoint[] = [];

        for (let i = days - 1; i >= 0; i--) {
            const d = new Date();
            d.setDate(d.getDate() - i);
            const key = toDateKey(d);
            const day = history[key];
            // 30 weekday names would overlap, so the month view labels by day of month
            const label = activeTab === "week" ? getDayLabel(key, locale) : String(d.getDate());

            if (day && day.total_sitting_seconds > 0) {
                const bd = day.breakdown;
                result.push({
                    day: label,
                    good: bd.GOOD ?? 0,
                    bad: (bd.WARNING ?? 0) + (bd.BAD ?? 0),
                    critical: bd.CRITICAL ?? 0,
                });
            } else {
                result.push({ day: label, good: 0, bad: 0, critical: 0 });
            }
        }
        return result;
    }, [history, activeTab, locale]);

    // ── Daily logs (sorted newest first) ──
    const dailyLogs = useMemo(() => {
        return Object.entries(history)
            .filter(([, d]) => d.total_sitting_seconds > 0)
            .sort(([a], [b]) => (a > b ? -1 : 1))
            .slice(0, 14)
            .map(([dateKey, day]) => ({
                key: dateKey,
                date: formatDateDisplay(dateKey, locale),
                duration: dur(day.total_sitting_seconds, lang),
                score: Math.round(day.ergonomic_score),
                status: dayStatus(day.ergonomic_score),
                goodTime: dur(day.states.GOOD, lang),
                badTime: dur((day.states.WARNING ?? 0) + (day.states.BAD ?? 0) + (day.states.CRITICAL ?? 0), lang),
            }));
    }, [history, lang, locale]);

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

    if (loading) {
        return (
            <div className="flex min-h-[60vh] flex-col items-center justify-center gap-3 text-muted" role="status">
                <Spinner className="h-6 w-6 text-accent" />
                <p className="text-sm">{t("Loading analytics…", "กำลังโหลดสถิติ…")}</p>
            </div>
        );
    }

    return (
        <>
            <PageHeader
                title={t("Analytics", "สถิติ")}
                description={t("How much of your sitting time was in good posture, day by day.",
                    "ภาพรวมพฤติกรรมการนั่งของคุณ ว่าแต่ละวันนั่งท่าดีเป็นสัดส่วนเท่าไร")}
                actions={
                    <Segmented label={t("Time range", "ช่วงเวลา")} value={activeTab} onChange={setActiveTab}
                        options={[{ value: "week", label: t("7 days", "7 วัน") }, { value: "month", label: t("30 days", "30 วัน") }] as const} />
                }
            />

            {!backendOnline && (
                <Banner color={TONE.warn} icon={<IconAlert className="h-5 w-5" />} title={t("Backend offline", "backend ไม่ทำงาน")}>
                    {t("Cannot reach the backend at", "เชื่อมต่อ backend ที่")} <code className="font-mono">{API_LABEL}</code>{" "}
                    {t("Start it to load your history.", "ไม่ได้ เปิด backend เพื่อโหลดประวัติของคุณ")}
                </Banner>
            )}

            {/* ── KPI strip ── */}
            <div className="mb-5 grid grid-cols-2 gap-3 lg:grid-cols-4">
                <StatTile label={t("Active days", "วันที่ใช้งาน")} value={aggregateStats.totalSessions}
                    hint={activeTab === "week" ? t("Last 7 days", "7 วันล่าสุด") : t("Last 30 days", "30 วันล่าสุด")} icon={<IconChart />} color={TONE.accent} />
                <StatTile label={t("Good posture", "นั่งท่าดี")} value={dur(goodSittingSec, lang)} hint={t("Today", "วันนี้")}
                    icon={<IconCheck />} color={TONE.good} />
                <StatTile label={t("Total sitting", "นั่งทั้งหมด")} value={dur(totalSittingSec, lang)} hint={t("Today", "วันนี้")}
                    icon={<IconClock />} color={TONE.info} />
                <StatTile label={t("Average score", "คะแนนเฉลี่ย")} value={aggregateStats.avgScore} unit="/100" hint={t("All recorded days", "ทุกวันที่บันทึกไว้")}
                    icon={<IconStar />} color={TONE.away} />
            </div>

            {/* ── Score + breakdown ── */}
            <div className="mb-5 grid gap-5 lg:grid-cols-3">
                <Card className="flex flex-col p-5">
                    <CardHeader title={t("Today's ergonomic score", "คะแนนการนั่งวันนี้")}
                        description={t("Share of today's sitting time in good posture", "สัดส่วนเวลาที่นั่งท่าดีวันนี้")} />
                    <div className="flex flex-1 items-center justify-center py-6">
                        <ScoreGauge score={Math.round(ergScore)} empty={totalSittingSec === 0} />
                    </div>
                    <dl className="space-y-2.5 border-t border-line pt-4 text-sm">
                        <div className="flex justify-between">
                            <dt className="text-muted">{t("Good posture", "นั่งท่าดี")}</dt>
                            <dd className="font-mono text-good tabular-nums">{dur(goodSittingSec, lang)}</dd>
                        </div>
                        <div className="flex justify-between">
                            <dt className="text-muted">{t("Total sitting", "นั่งทั้งหมด")}</dt>
                            <dd className="font-mono text-fg tabular-nums">{dur(totalSittingSec, lang)}</dd>
                        </div>
                    </dl>
                </Card>

                <Card className="p-5 lg:col-span-2">
                    <CardHeader title={t("Posture breakdown", "สัดส่วนท่านั่ง")} description={t("Today's sitting time by posture", "เวลานั่งวันนี้แยกตามท่า")}
                        action={<Badge color={backendOnline ? TONE.accent : TONE.idle} dot pulse={backendOnline}>
                            {backendOnline ? t("Live", "สด") : t("Offline", "ออฟไลน์")}</Badge>} />
                    <div className="mt-6">
                        <DonutChart data={todayBreakdown} />
                    </div>
                </Card>
            </div>

            {/* ── Daily trends ── */}
            <Card className="mb-5 p-5">
                <CardHeader title={t("Daily trends", "แนวโน้มรายวัน")} description={t("Share of sitting time in each posture, per day", "สัดส่วนเวลานั่งในแต่ละท่า รายวัน")}
                    action={trendImproving !== null && (
                        <Badge color={trendImproving ? TONE.good : TONE.warn}>
                            {trendImproving ? <IconTrendDown className="h-3.5 w-3.5" /> : <IconTrendUp className="h-3.5 w-3.5" />}
                            {trendImproving ? t("Bad posture decreasing", "นั่งผิดท่าลดลง") : t("Bad posture increasing", "นั่งผิดท่าเพิ่มขึ้น")}
                        </Badge>
                    )} />
                <div className="mt-6">
                    <LineChart data={dailyTrends} />
                </div>
            </Card>

            {/* ── Daily logs ── */}
            <Card className="overflow-hidden">
                <div className="p-5">
                    <CardHeader title={t("Daily summary", "สรุปรายวัน")} description={t("Last 14 recorded days", "14 วันล่าสุดที่มีบันทึก")}
                        action={<Badge>{t(`${dailyLogs.length} days`, `${dailyLogs.length} วัน`)}</Badge>} />
                </div>
                {dailyLogs.length === 0 ? (
                    <EmptyState icon={<IconChart className="h-5 w-5" />} title={t("No daily records yet", "ยังไม่มีบันทึกรายวัน")}
                        body={t("Start using the posture monitor to build your history.", "เริ่มใช้งานเพื่อสร้างประวัติการนั่งของคุณ")} />
                ) : (
                    <div className="overflow-x-auto">
                        <table className="w-full min-w-[640px] text-sm">
                            <thead>
                                <tr className="border-y border-line bg-bg/40">
                                    {[t("Date", "วันที่"), t("Duration", "เวลานั่ง"), t("Good time", "ท่าดี"),
                                        t("Off-posture", "ผิดท่า"), t("Score", "คะแนน"), t("Status", "ผลลัพธ์")].map((h) => (
                                        <th key={h} scope="col" className="px-5 py-2.5 text-left text-xs font-medium text-subtle">{h}</th>
                                    ))}
                                </tr>
                            </thead>
                            <tbody className="divide-y divide-line">
                                {dailyLogs.map((log) => (
                                    <tr key={log.key} className="transition-colors hover:bg-surface-2/50">
                                        <td className="px-5 py-3 text-fg">{log.date}</td>
                                        <td className="px-5 py-3 font-mono text-muted tabular-nums">{log.duration}</td>
                                        <td className="px-5 py-3 font-mono text-good tabular-nums">{log.goodTime}</td>
                                        <td className="px-5 py-3 font-mono text-warn tabular-nums">{log.badTime}</td>
                                        <td className="px-5 py-3">
                                            <div className="flex items-center gap-3">
                                                <ProgressBar value={log.score} color={scoreColor(log.score)} label={t(`Score ${log.score}`, `คะแนน ${log.score}`)} className="w-20" />
                                                <span className="font-mono text-xs text-fg tabular-nums">{log.score}</span>
                                            </div>
                                        </td>
                                        <td className="px-5 py-3"><Badge color={log.status.color}>{log.status.label[lang]}</Badge></td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                )}
            </Card>
        </>
    );
}
