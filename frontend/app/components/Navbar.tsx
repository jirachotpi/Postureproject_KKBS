"use client";
import { useEffect, useState, useSyncExternalStore } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { API_LABEL, BackendMismatchError, getJson, isHealth, type Health } from "../lib/api";
import { setLang, useI18n, type Text } from "../lib/i18n";
import { TONE, cx } from "./ui";
import { IconMoon, IconSun } from "./icons";

const NAV_LINKS: { href: string; label: Text }[] = [
    { href: "/", label: { en: "Dashboard", th: "แดชบอร์ด" } },
    { href: "/analytics", label: { en: "Analytics", th: "สถิติ" } },
    { href: "/achievements", label: { en: "Streaks", th: "ความต่อเนื่อง" } },
    { href: "/exercises", label: { en: "Exercises", th: "ท่ายืดเหยียด" } },
    { href: "/settings", label: { en: "Settings", th: "ตั้งค่า" } },
];

// ─── Language ─────────────────────────────────────────────────────────────────
function LanguageToggle() {
    const { lang, t } = useI18n();

    // Screen readers and the browser's spell checker follow <html lang>
    useEffect(() => { document.documentElement.lang = lang; }, [lang]);

    const next = lang === "th" ? "en" : "th";
    return (
        <button
            type="button"
            onClick={() => setLang(next)}
            aria-label={t("เปลี่ยนเป็นภาษาไทย", "Switch to English")}
            title={t("ภาษาไทย", "English")}
            lang={next}
            className="grid h-9 min-w-9 cursor-pointer place-items-center rounded-md px-2 text-xs font-semibold text-muted transition-colors hover:bg-surface-2 hover:text-fg"
        >
            {next === "th" ? "ไทย" : "EN"}
        </button>
    );
}

// ─── Theme ────────────────────────────────────────────────────────────────────
// The .dark class on <html> is the source of truth; layout.tsx sets it before
// first paint from localStorage, so the page never flashes the wrong theme.
function subscribeTheme(onChange: () => void) {
    const observer = new MutationObserver(onChange);
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
    return () => observer.disconnect();
}

function ThemeToggle() {
    const { t } = useI18n();
    const dark = useSyncExternalStore(
        subscribeTheme,
        () => document.documentElement.classList.contains("dark"),
        () => false,
    );

    const toggle = () => {
        const next = !dark;
        document.documentElement.classList.toggle("dark", next);
        try { localStorage.setItem("theme", next ? "dark" : "light"); } catch { /* private mode */ }
    };

    return (
        <button
            type="button"
            onClick={toggle}
            aria-label={dark ? t("Switch to light theme", "เปลี่ยนเป็นธีมสว่าง") : t("Switch to dark theme", "เปลี่ยนเป็นธีมมืด")}
            title={dark ? t("Light theme", "ธีมสว่าง") : t("Dark theme", "ธีมมืด")}
            className="grid h-9 w-9 cursor-pointer place-items-center rounded-md text-muted transition-colors hover:bg-surface-2 hover:text-fg"
        >
            {dark ? <IconSun /> : <IconMoon />}
        </button>
    );
}

// ─── Navbar ───────────────────────────────────────────────────────────────────
export default function Navbar() {
    const { t, pick } = useI18n();
    const pathname = usePathname();
    const [health, setHealth] = useState<Health | null>(null);
    // Something answered, but not with the NangTrong /health shape
    const [wrongService, setWrongService] = useState(false);

    // Poll the backend so the status reflects reality, not a hard-coded "Live"
    useEffect(() => {
        let cancelled = false;
        const check = async () => {
            try {
                const data = await getJson<Health>("/health", isHealth);
                if (!cancelled) { setHealth(data); setWrongService(false); }
            } catch (err) {
                if (!cancelled) { setHealth(null); setWrongService(err instanceof BackendMismatchError); }
            }
        };
        check();
        const id = setInterval(check, 5000);
        return () => { cancelled = true; clearInterval(id); };
    }, []);

    const status = wrongService
        ? { color: TONE.crit, label: t("Wrong backend", "backend ไม่ถูกตัว") }
        : !health
        ? { color: TONE.idle, label: t("Backend offline", "backend ไม่ทำงาน") }
        : !health.camera.online
            ? { color: TONE.warn, label: t("No camera", "ไม่มีกล้อง") }
            : { color: TONE.good, label: t("Live", "ออนไลน์") };
    const storage = health?.storage === "mongodb" ? "MongoDB" : t("local JSON file", "ไฟล์ JSON ในเครื่อง");
    const statusDetail = wrongService
        ? t(`Another app is answering at ${API_LABEL}. Stop it, or point NEXT_PUBLIC_API_BASE at the NangTrong backend.`,
            `มีโปรแกรมอื่นตอบอยู่ที่ ${API_LABEL} ให้ปิดโปรแกรมนั้น หรือตั้ง NEXT_PUBLIC_API_BASE ให้ชี้ไปที่ backend ของ NangTrong`)
        : health
        ? t(`Backend ${API_LABEL} · storage: ${storage}`, `backend ${API_LABEL} · ที่เก็บข้อมูล: ${storage}`)
        : t(`Cannot reach ${API_LABEL}`, `เชื่อมต่อ ${API_LABEL} ไม่ได้`);

    const isActive = (href: string) => (href === "/" ? pathname === "/" : pathname.startsWith(href));

    const links = (className: string) => NAV_LINKS.map(({ href, label }) => {
        const active = isActive(href);
        return (
            <Link
                key={href}
                href={href}
                aria-current={active ? "page" : undefined}
                className={cx(
                    "relative flex h-full shrink-0 items-center text-sm transition-colors",
                    active
                        ? "font-medium text-fg after:absolute after:inset-x-0 after:bottom-0 after:h-0.5 after:bg-fg"
                        : "text-muted hover:text-fg",
                    className,
                )}
            >
                {pick(label)}
            </Link>
        );
    });

    return (
        <header className="sticky top-0 z-40 border-b border-line bg-bg/90 backdrop-blur">
            <div className="mx-auto flex h-14 w-full max-w-7xl items-center gap-10 px-4 sm:px-6 lg:px-8">
                <Link href="/" className="text-[17px] font-semibold tracking-[-0.02em] text-fg">
                    NangTrong
                </Link>

                <nav aria-label={t("Main", "เมนูหลัก")} className="hidden h-full items-center gap-7 md:flex">
                    {links("")}
                </nav>

                <div className="ml-auto flex items-center gap-2">
                    <span className="hidden items-center gap-2 px-2 text-xs text-muted sm:flex" title={statusDetail} role="status">
                        <span className="h-2 w-2 rounded-full" style={{ background: status.color }} aria-hidden="true" />
                        {status.label}
                    </span>
                    <LanguageToggle />
                    <ThemeToggle />
                </div>
            </div>

            {/* Mobile: the same links as a scrollable row */}
            <nav aria-label={t("Main", "เมนูหลัก")} className="flex h-11 items-center gap-6 overflow-x-auto border-t border-line px-4 [scrollbar-width:none] sm:px-6 md:hidden [&::-webkit-scrollbar]:hidden">
                {links("")}
            </nav>
        </header>
    );
}
