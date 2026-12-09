"use client";
import { useEffect, useState, useSyncExternalStore } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { API_LABEL, BackendMismatchError, getJson, isHealth, type Health } from "../lib/api";
import { TONE, cx } from "./ui";
import { IconMoon, IconSun } from "./icons";

const NAV_LINKS = [
    { href: "/", label: "Dashboard" },
    { href: "/analytics", label: "Analytics" },
    { href: "/achievements", label: "Streaks" },
    { href: "/exercises", label: "Exercises" },
    { href: "/settings", label: "Settings" },
];

// ─── Theme ────────────────────────────────────────────────────────────────────
// The .dark class on <html> is the source of truth; layout.tsx sets it before
// first paint from localStorage, so the page never flashes the wrong theme.
function subscribeTheme(onChange: () => void) {
    const observer = new MutationObserver(onChange);
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
    return () => observer.disconnect();
}

function ThemeToggle() {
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
            aria-label={dark ? "Switch to light theme" : "Switch to dark theme"}
            title={dark ? "Light theme" : "Dark theme"}
            className="grid h-9 w-9 cursor-pointer place-items-center rounded-md text-muted transition-colors hover:bg-surface-2 hover:text-fg"
        >
            {dark ? <IconSun /> : <IconMoon />}
        </button>
    );
}

// ─── Navbar ───────────────────────────────────────────────────────────────────
export default function Navbar() {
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
        ? { color: TONE.crit, label: "Wrong backend" }
        : !health
        ? { color: TONE.idle, label: "Backend offline" }
        : !health.camera.online
            ? { color: TONE.warn, label: "No camera" }
            : { color: TONE.good, label: "Live" };
    const statusDetail = wrongService
        ? `Another app is answering at ${API_LABEL}. Stop it, or point NEXT_PUBLIC_API_BASE at the NangTrong backend.`
        : health
        ? `Backend ${API_LABEL} · storage: ${health.storage === "mongodb" ? "MongoDB" : "local JSON file"}`
        : `Cannot reach ${API_LABEL}`;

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
                {label}
            </Link>
        );
    });

    return (
        <header className="sticky top-0 z-40 border-b border-line bg-bg/90 backdrop-blur">
            <div className="mx-auto flex h-14 w-full max-w-7xl items-center gap-10 px-4 sm:px-6 lg:px-8">
                <Link href="/" className="text-[17px] font-semibold tracking-[-0.02em] text-fg">
                    NangTrong
                </Link>

                <nav aria-label="Main" className="hidden h-full items-center gap-7 md:flex">
                    {links("")}
                </nav>

                <div className="ml-auto flex items-center gap-2">
                    <span className="hidden items-center gap-2 px-2 text-xs text-muted sm:flex" title={statusDetail} role="status">
                        <span className="h-2 w-2 rounded-full" style={{ background: status.color }} aria-hidden="true" />
                        {status.label}
                    </span>
                    <ThemeToggle />
                </div>
            </div>

            {/* Mobile: the same links as a scrollable row */}
            <nav aria-label="Main" className="flex h-11 items-center gap-6 overflow-x-auto border-t border-line px-4 [scrollbar-width:none] sm:px-6 md:hidden [&::-webkit-scrollbar]:hidden">
                {links("")}
            </nav>
        </header>
    );
}
