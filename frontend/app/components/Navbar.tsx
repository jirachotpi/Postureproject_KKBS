"use client";
import { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { API_BASE, type Health } from "../lib/api";

const NAV_LINKS = [
    {
        href: "/",
        label: "Dashboard",
        icon: (
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-4 h-4">
                <rect x="3" y="3" width="7" height="7" rx="1" /><rect x="14" y="3" width="7" height="7" rx="1" />
                <rect x="3" y="14" width="7" height="7" rx="1" /><rect x="14" y="14" width="7" height="7" rx="1" />
            </svg>
        ),
    },
    {
        href: "/analytics",
        label: "Analytics",
        icon: (
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-4 h-4">
                <line x1="18" y1="20" x2="18" y2="10" /><line x1="12" y1="20" x2="12" y2="4" /><line x1="6" y1="20" x2="6" y2="14" />
            </svg>
        ),
    },
    {
        href: "/achievements",
        label: "Streaks",
        icon: (
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-4 h-4">
                <path d="M6 9H4.5a2.5 2.5 0 0 1 0-5H6" /><path d="M18 9h1.5a2.5 2.5 0 0 0 0-5H18" />
                <path d="M4 22h16" /><path d="M10 14.66V17c0 .55-.47.98-.97 1.21C7.85 18.75 7 20.24 7 22" />
                <path d="M14 14.66V17c0 .55.47.98.97 1.21C16.15 18.75 17 20.24 17 22" />
                <path d="M18 2H6v7a6 6 0 0 0 12 0V2z" />
            </svg>
        ),
    },
    {
        href: "/exercises",
        label: "Exercises",
        icon: (
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-4 h-4">
                <path d="M18 8h1a4 4 0 0 1 0 8h-1" /><path d="M2 8h16v9a4 4 0 0 1-4 4H6a4 4 0 0 1-4-4V8z" />
                <line x1="6" y1="1" x2="6" y2="4" /><line x1="10" y1="1" x2="10" y2="4" /><line x1="14" y1="1" x2="14" y2="4" />
            </svg>
        ),
    },
    {
        href: "/settings",
        label: "Settings",
        icon: (
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" className="w-4 h-4">
                <circle cx="12" cy="12" r="3" />
                <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06A1.65 1.65 0 0 0 4.68 15a1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06A1.65 1.65 0 0 0 9 4.68a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06A1.65 1.65 0 0 0 19.4 9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" />
            </svg>
        ),
    },
];

export default function Navbar() {
    const pathname = usePathname();
    const [mobileOpen, setMobileOpen] = useState(false);
    const [health, setHealth] = useState<Health | null>(null);

    // Poll the backend so the status pill reflects reality, not a hard-coded "Live"
    useEffect(() => {
        let cancelled = false;
        const check = async () => {
            try {
                const res = await fetch(`${API_BASE}/health`, { cache: "no-store" });
                const data: Health = await res.json();
                if (!cancelled) setHealth(data);
            } catch {
                if (!cancelled) setHealth(null);
            }
        };
        check();
        const id = setInterval(check, 5000);
        return () => { cancelled = true; clearInterval(id); };
    }, []);

    const pill = !health
        ? { color: "#94A3B8", label: "Backend offline", pulse: false }
        : !health.camera.online
            ? { color: "#F59E0B", label: "No camera", pulse: false }
            : { color: "#22C55E", label: "Live", pulse: true };

    return (
        <>
            <nav
                className="sticky top-0 z-50 w-full"
                style={{
                    background: "rgba(255,255,255,0.82)",
                    backdropFilter: "blur(16px)",
                    WebkitBackdropFilter: "blur(16px)",
                    borderBottom: "1px solid rgba(226,232,240,0.8)",
                    fontFamily: "var(--font-jakarta,'Plus Jakarta Sans',sans-serif)",
                }}
            >
                <div className="max-w-screen-xl mx-auto px-5 md:px-8 h-16 flex items-center justify-between">

                    {/* Logo */}
                    <Link href="/" className="flex items-center gap-2.5 group">

                        <span className="font-extrabold text-slate-900 text-base tracking-tight group-hover:opacity-80 transition">
                            OhO<span style={{ background: "linear-gradient(135deg,#4F7CFF,#A855F7)", WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent" }}></span>
                        </span>
                    </Link>

                    {/* Desktop nav links */}
                    <div className="hidden md:flex items-center gap-1">
                        {NAV_LINKS.map(link => {
                            const active = pathname === link.href;
                            return (
                                <Link key={link.href} href={link.href}
                                    className="flex items-center gap-2 px-4 py-2 rounded-xl text-sm font-semibold transition-all"
                                    style={active
                                        ? { background: "linear-gradient(135deg,#EEF2FF,#F5F3FF)", color: "#4F7CFF" }
                                        : { color: "#64748B" }
                                    }
                                >
                                    <span style={active ? { color: "#4F7CFF" } : { color: "#94A3B8" }}>{link.icon}</span>
                                    {link.label}
                                </Link>
                            );
                        })}
                    </div>

                    {/* Backend status pill (desktop) */}
                    <div className="hidden md:flex items-center gap-2 px-3 py-1.5 rounded-full bg-slate-50 border border-slate-200"
                        title={health ? `Storage: ${health.storage === "mongodb" ? "MongoDB" : "local JSON file"}` : API_BASE}>
                        <div className={`w-1.5 h-1.5 rounded-full ${pill.pulse ? "animate-pulse" : ""}`} style={{ backgroundColor: pill.color }} />
                        <span className="text-xs font-semibold text-slate-500">{pill.label}</span>
                    </div>

                    {/* Mobile hamburger */}
                    <button
                        className="md:hidden w-9 h-9 flex items-center justify-center rounded-xl border border-slate-200 text-slate-500 bg-white"
                        onClick={() => setMobileOpen(o => !o)}
                        aria-label="Toggle menu"
                    >
                        {mobileOpen
                            ? <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" className="w-4 h-4"><line x1="18" y1="6" x2="6" y2="18" /><line x1="6" y1="6" x2="18" y2="18" /></svg>
                            : <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" className="w-4 h-4"><line x1="3" y1="6" x2="21" y2="6" /><line x1="3" y1="12" x2="21" y2="12" /><line x1="3" y1="18" x2="21" y2="18" /></svg>
                        }
                    </button>
                </div>

                {/* Mobile dropdown */}
                {mobileOpen && (
                    <div className="md:hidden border-t border-slate-100 px-4 pb-4 pt-2 space-y-1 bg-white/95 backdrop-blur">
                        {NAV_LINKS.map(link => {
                            const active = pathname === link.href;
                            return (
                                <Link key={link.href} href={link.href}
                                    onClick={() => setMobileOpen(false)}
                                    className="flex items-center gap-3 px-4 py-3 rounded-xl text-sm font-semibold transition-all"
                                    style={active
                                        ? { background: "linear-gradient(135deg,#EEF2FF,#F5F3FF)", color: "#4F7CFF" }
                                        : { color: "#64748B" }
                                    }
                                >
                                    <span style={active ? { color: "#4F7CFF" } : { color: "#94A3B8" }}>{link.icon}</span>
                                    {link.label}
                                </Link>
                            );
                        })}
                    </div>
                )}
            </nav>

            {/* Mobile bottom tab bar */}
            <div
                className="md:hidden fixed bottom-0 left-0 right-0 z-50 border-t"
                style={{
                    background: "rgba(255,255,255,0.92)",
                    backdropFilter: "blur(16px)",
                    borderColor: "rgba(226,232,240,0.8)",
                    fontFamily: "var(--font-jakarta,'Plus Jakarta Sans',sans-serif)",
                }}
            >
                <div className="flex items-center">
                    {NAV_LINKS.map(link => {
                        const active = pathname === link.href;
                        return (
                            <Link key={link.href} href={link.href}
                                className="flex-1 flex flex-col items-center gap-1 py-3 transition-all"
                                style={{ color: active ? "#4F7CFF" : "#94A3B8" }}
                            >
                                <span className={`transition-transform ${active ? "scale-110" : ""}`}>{link.icon}</span>
                                <span className="text-xs font-bold">{link.label}</span>
                                {active && <div className="w-1 h-1 rounded-full" style={{ background: "#4F7CFF" }} />}
                            </Link>
                        );
                    })}
                </div>
            </div>
        </>
    );
}
