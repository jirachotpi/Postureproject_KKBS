"use client";
import { useState, useEffect, useMemo } from "react";

import { API_LABEL, getJson, isHistory, toDateKey, parseDateKey, daysAgo } from "../lib/api";
import { useI18n, type Text } from "../lib/i18n";
import { Badge, Banner, Card, CardHeader, PageHeader, ProgressBar, Segmented, StatTile, TONE, alpha, cx } from "../components/ui";
import { IconActivity, IconAlert, IconAward, IconCheck, IconFlame, IconLock, IconStar, IconTrophy } from "../components/icons";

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
        const key = toDateKey(daysAgo(i)); // count back from today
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
    const totalDays = sorted.length;
    const activeDays = sorted.filter(([, d]) => d.total_sitting_seconds > 0).length;
    const perfectDays = sorted.filter(([, d]) => d.ergonomic_score >= 95).length;
    let criticalFreeDays = 0;
    let criticalFreeStreak = 0;
    let bestCritFreeStreak = 0;

    // Process newest → oldest for current streak
    for (let i = 0; i < sorted.length; i++) {
        const [dateKey, day] = sorted[i];
        if (day.total_sitting_seconds === 0) break;

        const date = parseDateKey(dateKey);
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
        const date = parseDateKey(dateKey);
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
    title: Text;
    desc: Text;
    requirement: Text;
    tier: BadgeTier;
    category: "streak" | "quality" | "consistency";
    check: (s: ReturnType<typeof computeStats>) => boolean;
    progress?: (s: ReturnType<typeof computeStats>) => { current: number; max: number };
}

const BADGES: BadgeDef[] = [
    // ── Streak badges ──
    {
        id: "streak_1",
        title: { en: "First Step", th: "ก้าวแรก" },
        desc: { en: "Begin your posture journey", th: "เริ่มต้นดูแลท่านั่ง" },
        requirement: { en: "Log 1 active day", th: "ใช้งาน 1 วัน" }, tier: "bronze", category: "streak",
        check: s => s.totalDays >= 1,
        progress: s => ({ current: Math.min(s.totalDays, 1), max: 1 }),
    },
    {
        id: "streak_3",
        title: { en: "On a Roll", th: "ติดลม" },
        desc: { en: "3 consecutive days with posture data", th: "มีข้อมูลท่านั่งติดกัน 3 วัน" },
        requirement: { en: "3-day streak", th: "ต่อเนื่อง 3 วัน" }, tier: "bronze", category: "streak",
        check: s => s.bestStreak >= 3,
        progress: s => ({ current: Math.min(s.bestStreak, 3), max: 3 }),
    },
    {
        id: "streak_7",
        title: { en: "Week Warrior", th: "นักสู้ประจำสัปดาห์" },
        desc: { en: "A full week of tracked posture", th: "ติดตามท่านั่งครบหนึ่งสัปดาห์" },
        requirement: { en: "7-day streak", th: "ต่อเนื่อง 7 วัน" }, tier: "silver", category: "streak",
        check: s => s.bestStreak >= 7,
        progress: s => ({ current: Math.min(s.bestStreak, 7), max: 7 }),
    },
    {
        id: "streak_14",
        title: { en: "Fortnight", th: "สองสัปดาห์" },
        desc: { en: "Two solid weeks of dedication", th: "ตั้งใจต่อเนื่องสองสัปดาห์เต็ม" },
        requirement: { en: "14-day streak", th: "ต่อเนื่อง 14 วัน" }, tier: "silver", category: "streak",
        check: s => s.bestStreak >= 14,
        progress: s => ({ current: Math.min(s.bestStreak, 14), max: 14 }),
    },
    {
        id: "streak_30",
        title: { en: "Month Master", th: "เจ้าแห่งเดือน" },
        desc: { en: "30-day unbroken posture streak", th: "ติดตามท่านั่งไม่ขาดเลย 30 วัน" },
        requirement: { en: "30-day streak", th: "ต่อเนื่อง 30 วัน" }, tier: "gold", category: "streak",
        check: s => s.bestStreak >= 30,
        progress: s => ({ current: Math.min(s.bestStreak, 30), max: 30 }),
    },
    {
        id: "streak_100",
        title: { en: "Century", th: "ร้อยวัน" },
        desc: { en: "An extraordinary 100-day achievement", th: "ความสำเร็จสุดพิเศษ 100 วัน" },
        requirement: { en: "100-day streak", th: "ต่อเนื่อง 100 วัน" }, tier: "platinum", category: "streak",
        check: s => s.bestStreak >= 100,
        progress: s => ({ current: Math.min(s.bestStreak, 100), max: 100 }),
    },
    // ── Quality badges ──
    {
        id: "no_critical_3",
        title: { en: "Mindful Sitter", th: "นั่งอย่างมีสติ" },
        desc: { en: "3 days without any CRITICAL posture", th: "3 วันที่ไม่มีช่วงผิดท่ามากเลย" },
        requirement: { en: "3 consecutive critical-free days", th: "ไม่มีผิดท่ามากติดกัน 3 วัน" }, tier: "bronze", category: "quality",
        check: s => s.bestCritFreeStreak >= 3,
        progress: s => ({ current: Math.min(s.bestCritFreeStreak, 3), max: 3 }),
    },
    {
        id: "no_critical_7",
        title: { en: "Posture Guardian", th: "ผู้พิทักษ์ท่านั่ง" },
        desc: { en: "A full week without a single CRITICAL session", th: "หนึ่งสัปดาห์เต็มโดยไม่มีช่วงผิดท่ามากเลย" },
        requirement: { en: "7 consecutive critical-free days", th: "ไม่มีผิดท่ามากติดกัน 7 วัน" }, tier: "silver", category: "quality",
        check: s => s.bestCritFreeStreak >= 7,
        progress: s => ({ current: Math.min(s.bestCritFreeStreak, 7), max: 7 }),
    },
    {
        id: "perfect_day",
        title: { en: "Perfect Form", th: "ท่าสมบูรณ์แบบ" },
        desc: { en: "An exceptional day of posture awareness", th: "วันที่ใส่ใจท่านั่งได้ยอดเยี่ยม" },
        requirement: { en: "Ergonomic score ≥ 95 on any day", th: "คะแนนการนั่ง ≥ 95 วันใดก็ได้" }, tier: "gold", category: "quality",
        check: s => s.perfectDays >= 1,
        progress: s => ({ current: Math.min(s.perfectDays, 1), max: 1 }),
    },
    {
        id: "avg_score_80",
        title: { en: "Consistent Excellence", th: "ดีสม่ำเสมอ" },
        desc: { en: "Maintaining high average ergonomic score", th: "รักษาคะแนนเฉลี่ยให้สูงไว้ได้" },
        requirement: { en: "Average score ≥ 80 across all sessions", th: "คะแนนเฉลี่ยทุกวัน ≥ 80" }, tier: "gold", category: "quality",
        check: s => s.avgScore >= 80,
        progress: s => ({ current: Math.min(s.avgScore, 80), max: 80 }),
    },
    // ── Consistency badges ──
    {
        id: "days_7",
        title: { en: "Regular", th: "ขาประจำ" },
        desc: { en: "Tracked posture for 7 total days", th: "ติดตามท่านั่งรวม 7 วัน" },
        requirement: { en: "7 active days (any)", th: "ใช้งานรวม 7 วัน (ไม่ต้องติดกัน)" }, tier: "bronze", category: "consistency",
        check: s => s.totalDays >= 7,
        progress: s => ({ current: Math.min(s.totalDays, 7), max: 7 }),
    },
    {
        id: "days_30",
        title: { en: "Committed", th: "มุ่งมั่น" },
        desc: { en: "30 total days of monitoring", th: "ติดตามท่านั่งรวม 30 วัน" },
        requirement: { en: "30 active days (any)", th: "ใช้งานรวม 30 วัน (ไม่ต้องติดกัน)" }, tier: "silver", category: "consistency",
        check: s => s.totalDays >= 30,
        progress: s => ({ current: Math.min(s.totalDays, 30), max: 30 }),
    },
    {
        id: "no_critical_total_14",
        title: { en: "Discipline", th: "มีวินัย" },
        desc: { en: "Most of your days are CRITICAL-free", th: "วันส่วนใหญ่ไม่มีช่วงผิดท่ามาก" },
        requirement: { en: "14 total critical-free days", th: "ไม่มีผิดท่ามากรวม 14 วัน" }, tier: "gold", category: "consistency",
        check: s => s.criticalFreeDays >= 14,
        progress: s => ({ current: Math.min(s.criticalFreeDays, 14), max: 14 }),
    },
];


// ─── Tier styles ─────────────────────────────────────────────────────────────
const TIER: Record<BadgeTier, { label: Text; color: string }> = {
    bronze: { label: { en: "Bronze", th: "ทองแดง" }, color: "var(--bronze)" },
    silver: { label: { en: "Silver", th: "เงิน" }, color: "var(--silver)" },
    gold: { label: { en: "Gold", th: "ทอง" }, color: "var(--gold)" },
    platinum: { label: { en: "Platinum", th: "แพลทินัม" }, color: TONE.away },
};

const CATEGORY_ICON: Record<BadgeDef["category"], React.ReactNode> = {
    streak: <IconTrophy className="h-5 w-5" />,
    quality: <IconStar className="h-5 w-5" />,
    consistency: <IconActivity className="h-5 w-5" />,
};

// ─── Badge Card ───────────────────────────────────────────────────────────────
function BadgeCard({ badge, unlocked, stats }: { badge: BadgeDef; unlocked: boolean; stats: ReturnType<typeof computeStats> }) {
    const { t, pick } = useI18n();
    const tier = TIER[badge.tier];
    const prog = badge.progress?.(stats);
    const pct = prog ? Math.round((prog.current / prog.max) * 100) : (unlocked ? 100 : 0);

    return (
        <div className={cx("flex flex-col rounded-xl border p-4 transition-colors duration-150",
            unlocked ? "bg-surface-2/60 hover:bg-surface-2" : "border-line bg-bg/30")}
            style={unlocked ? { borderColor: alpha(tier.color, 30) } : undefined}>
            <div className="flex items-start gap-3">
                <span className="grid h-11 w-11 shrink-0 place-items-center rounded-xl ring-1"
                    style={unlocked
                        ? { background: alpha(tier.color, 10), color: tier.color, ["--tw-ring-color" as string]: alpha(tier.color, 30) }
                        : { background: TONE.surface, color: TONE.idle, ["--tw-ring-color" as string]: TONE.grid }}>
                    {unlocked ? CATEGORY_ICON[badge.category] : <IconLock className="h-4 w-4" />}
                </span>
                <div className="min-w-0 flex-1">
                    <div className="flex items-start justify-between gap-2">
                        <h3 className={cx("text-sm font-semibold leading-tight", unlocked ? "text-fg" : "text-muted")}>{pick(badge.title)}</h3>
                        <Badge color={unlocked ? tier.color : TONE.idle}>{pick(tier.label)}</Badge>
                    </div>
                    <p className="mt-1 text-xs leading-relaxed text-subtle">{pick(badge.desc)}</p>
                </div>
            </div>

            <div className="mt-auto pt-4">
                <div className="mb-1.5 flex items-center justify-between gap-2 text-xs">
                    <span className="truncate text-subtle">{pick(badge.requirement)}</span>
                    <span className="flex shrink-0 items-center gap-1 font-mono tabular-nums" style={{ color: unlocked ? tier.color : TONE.idle }}>
                        {unlocked && <IconCheck className="h-3.5 w-3.5" />}
                        {prog ? `${prog.current}/${prog.max}` : (unlocked ? t("Done", "สำเร็จ") : "—")}
                    </span>
                </div>
                <ProgressBar value={pct} color={unlocked ? tier.color : TONE.idle} label={t(`${badge.title.en} progress`, `ความคืบหน้า ${badge.title.th}`)} />
            </div>
        </div>
    );
}

// ─── Streak Calendar ─────────────────────────────────────────────────────────
const CAL_LEGEND: { color: string; label: Text }[] = [
    { color: TONE.good, label: { en: "≥ 90", th: "≥ 90" } },
    { color: TONE.info, label: { en: "75–89", th: "75–89" } },
    { color: TONE.warn, label: { en: "60–74", th: "60–74" } },
    { color: TONE.crit, label: { en: "< 60", th: "< 60" } },
    { color: TONE.grid, label: { en: "No data", th: "ไม่มีข้อมูล" } },
];

function StreakCalendar({ history }: { history: History }) {
    const { t, pick, locale } = useI18n();
    const cells = useMemo(() => {
        const result = [];
        for (let i = 27; i >= 0; i--) {
            const date = daysAgo(i);
            const key = toDateKey(date);
            const day = history[key];
            const score = day?.ergonomic_score ?? 0;
            result.push({ key, date, score, has: !!day && day.total_sitting_seconds > 0 });
        }
        return result;
    }, [history]);

    const getColor = (score: number, has: boolean) => {
        if (!has) return TONE.grid;
        if (score >= 90) return TONE.good;
        if (score >= 75) return TONE.info;
        if (score >= 60) return TONE.warn;
        return TONE.crit;
    };

    return (
        <div>
            <div className="mb-2 grid grid-cols-7 gap-1.5">
                {cells.slice(0, 7).map(c => (
                    <span key={c.key} className="text-center text-[10px] text-subtle">
                        {c.date.toLocaleDateString(locale, { weekday: "narrow" })}
                    </span>
                ))}
            </div>
            <div className="grid grid-cols-7 gap-1.5">
                {cells.map(c => {
                    const day = c.date.toLocaleDateString(locale, { day: "numeric", month: "short" });
                    const label = `${day}: ${c.has ? t(`score ${Math.round(c.score)}`, `คะแนน ${Math.round(c.score)}`) : t("no data", "ไม่มีข้อมูล")}`;
                    return (
                        <div key={c.key} title={label} aria-label={label} role="img"
                            className="aspect-square rounded-md ring-1 ring-inset ring-fg/5"
                            style={{ background: getColor(c.score, c.has), opacity: c.has ? 0.9 : 1 }} />
                    );
                })}
            </div>
            <div className="mt-4 flex flex-wrap gap-x-4 gap-y-2">
                {CAL_LEGEND.map(l => (
                    <span key={l.label.en} className="flex items-center gap-1.5 text-xs text-subtle">
                        <span className="h-2.5 w-2.5 rounded-sm" style={{ background: l.color }} aria-hidden="true" />
                        {pick(l.label)}
                    </span>
                ))}
            </div>
        </div>
    );
}

// ─── Main Page ────────────────────────────────────────────────────────────────
const CATEGORIES = [
    { key: "all", label: { en: "All", th: "ทั้งหมด" } },
    { key: "streak", label: { en: "Streaks", th: "ความต่อเนื่อง" } },
    { key: "quality", label: { en: "Quality", th: "คุณภาพ" } },
    { key: "consistency", label: { en: "Consistency", th: "สม่ำเสมอ" } },
] as const;

const CATEGORY_LABEL: Record<BadgeDef["category"], Text> = {
    streak: CATEGORIES[1].label, quality: CATEGORIES[2].label, consistency: CATEGORIES[3].label,
};

export default function AchievementsPage() {
    const { t, pick } = useI18n();
    const [history, setHistory] = useState<History>({});
    const [backendOnline, setBackendOnline] = useState(false);
    const [loaded, setLoaded] = useState(false);
    const [filter, setFilter] = useState<"all" | "streak" | "quality" | "consistency">("all");

    useEffect(() => {
        getJson<History>("/history", isHistory)
            .then(data => { setHistory(data); setBackendOnline(true); })
            .catch(() => { setHistory(generateMockHistory()); setBackendOnline(false); })
            .finally(() => setLoaded(true));
    }, []);

    const stats = useMemo(() => computeStats(history), [history]);
    const badges = useMemo(() => BADGES.map(b => ({ ...b, unlocked: b.check(stats) })), [stats]);
    const unlockedCount = badges.filter(b => b.unlocked).length;

    const filtered = filter === "all" ? badges : badges.filter(b => b.category === filter);
    const sorted = [...filtered].sort((a, b) => (b.unlocked ? 1 : 0) - (a.unlocked ? 1 : 0));

    const categoryProgress = (["streak", "quality", "consistency"] as const).map(cat => {
        const inCat = badges.filter(b => b.category === cat);
        return { cat, done: inCat.filter(b => b.unlocked).length, total: inCat.length };
    });

    return (
        <>
            <PageHeader
                title={t("Streaks & achievements", "ความต่อเนื่องและความสำเร็จ")}
                description={t("Build the habit: keep a daily streak, avoid critical posture, and unlock badges along the way.",
                    "สร้างนิสัยที่ดี ใช้งานต่อเนื่องทุกวัน เลี่ยงการนั่งผิดท่านานๆ แล้วปลดล็อกเหรียญรางวัลไปเรื่อยๆ")}
            />

            {loaded && !backendOnline && (
                <Banner color={TONE.warn} icon={<IconAlert className="h-5 w-5" />} title={t("Showing demo data", "กำลังแสดงข้อมูลตัวอย่าง")}>
                    {t("The backend at", "เชื่อมต่อ backend ที่")} <code className="font-mono">{API_LABEL}</code>{" "}
                    {t("is not reachable, so these numbers are sample history.", "ไม่ได้ ตัวเลขในหน้านี้จึงเป็นประวัติตัวอย่าง")}
                </Banner>
            )}

            {/* ── KPI strip ── */}
            <div className="mb-5 grid grid-cols-2 gap-3 lg:grid-cols-4">
                <StatTile label={t("Current streak", "ต่อเนื่องตอนนี้")} value={stats.currentStreak} unit={t(" days", " วัน")}
                    hint={t("Consecutive active days", "วันที่ใช้งานติดกัน")} icon={<IconFlame />} color={TONE.bad} />
                <StatTile label={t("Best streak", "ต่อเนื่องสูงสุด")} value={stats.bestStreak} unit={t(" days", " วัน")}
                    hint={t("Personal record", "สถิติส่วนตัว")} icon={<IconTrophy />} color="var(--gold)" />
                <StatTile label={t("Badges earned", "เหรียญที่ได้")} value={`${unlockedCount}/${BADGES.length}`}
                    hint={t("Achievements unlocked", "ความสำเร็จที่ปลดล็อกแล้ว")} icon={<IconAward />} color={TONE.away} />
                <StatTile label={t("Average score", "คะแนนเฉลี่ย")} value={stats.avgScore} unit="/100"
                    hint={t("Across all days", "จากทุกวัน")} icon={<IconStar />} color={TONE.good} />
            </div>

            <div className="grid gap-5 lg:grid-cols-3">
                {/* ── Calendar + category progress ── */}
                <div className="space-y-5">
                    <Card className="p-5">
                        <CardHeader title={t("Posture calendar", "ปฏิทินท่านั่ง")}
                            description={t("Last 28 days · colour shows the ergonomic score", "28 วันล่าสุด · สีแสดงคะแนนการนั่ง")}
                            action={<Badge color={TONE.bad}><IconFlame className="h-3.5 w-3.5" />{t(`${stats.currentStreak}d`, `${stats.currentStreak} วัน`)}</Badge>} />
                        <div className="mt-5">
                            <StreakCalendar history={history} />
                        </div>
                    </Card>

                    <Card className="p-5">
                        <CardHeader title={t("Progress by category", "ความคืบหน้าแต่ละหมวด")} />
                        <ul className="mt-4 space-y-4">
                            {categoryProgress.map(c => (
                                <li key={c.cat}>
                                    <div className="mb-1.5 flex items-center justify-between text-sm">
                                        <span className="flex items-center gap-2 text-muted">
                                            <span className="text-subtle [&>svg]:h-4 [&>svg]:w-4">{CATEGORY_ICON[c.cat]}</span>
                                            {pick(CATEGORY_LABEL[c.cat])}
                                        </span>
                                        <span className="font-mono text-xs text-fg tabular-nums">{c.done}/{c.total}</span>
                                    </div>
                                    <ProgressBar value={(c.done / c.total) * 100} label={t(`${CATEGORY_LABEL[c.cat].en} badges unlocked`, `เหรียญหมวด${CATEGORY_LABEL[c.cat].th}ที่ปลดล็อกแล้ว`)} />
                                </li>
                            ))}
                        </ul>
                    </Card>
                </div>

                {/* ── Badges ── */}
                <Card className="p-5 lg:col-span-2">
                    <div className="mb-5 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                        <CardHeader title={t("Badges", "เหรียญรางวัล")}
                            description={t(`${unlockedCount} of ${BADGES.length} unlocked`, `ปลดล็อกแล้ว ${unlockedCount} จาก ${BADGES.length}`)} />
                        <Segmented label={t("Badge category", "หมวดเหรียญ")} value={filter} onChange={setFilter}
                            options={CATEGORIES.map(c => ({ value: c.key, label: pick(c.label) }))} />
                    </div>
                    <div className="grid gap-3 sm:grid-cols-2">
                        {sorted.map(badge => (
                            <BadgeCard key={badge.id} badge={badge} unlocked={badge.unlocked} stats={stats} />
                        ))}
                    </div>
                </Card>
            </div>
        </>
    );
}
