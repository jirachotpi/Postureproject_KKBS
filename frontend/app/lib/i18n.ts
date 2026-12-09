// Thai / English UI language.
// The choice is saved in localStorage; with no choice the browser's language decides
// (Thai if the browser lists Thai, otherwise English). Static pages are prerendered
// in Thai, so an English visitor sees Thai for a moment while the page loads.

import { useSyncExternalStore } from "react";

export type Lang = "th" | "en";

/** A piece of UI text in both languages. */
export interface Text { en: string; th: string }

export const DEFAULT_LANG: Lang = "th";
const STORAGE_KEY = "lang";
const listeners = new Set<() => void>();

/** Current language outside React (alerts, notifications). */
export function readLang(): Lang {
    if (typeof window === "undefined") return DEFAULT_LANG;
    try {
        const saved = localStorage.getItem(STORAGE_KEY);
        if (saved === "th" || saved === "en") return saved;
    } catch { /* private mode */ }
    const prefs = navigator.languages?.length ? navigator.languages : [navigator.language];
    return prefs.some(l => l?.toLowerCase().startsWith("th")) ? "th" : "en";
}

export function setLang(lang: Lang): void {
    try { localStorage.setItem(STORAGE_KEY, lang); } catch { /* private mode */ }
    listeners.forEach(fn => fn());
}

function subscribe(onChange: () => void) {
    listeners.add(onChange);
    // Another tab changed the language
    const onStorage = (e: StorageEvent) => { if (e.key === STORAGE_KEY) onChange(); };
    window.addEventListener("storage", onStorage);
    return () => { listeners.delete(onChange); window.removeEventListener("storage", onStorage); };
}

export function useLang(): Lang {
    return useSyncExternalStore(subscribe, readLang, () => DEFAULT_LANG);
}

/**
 * `t("Settings", "ตั้งค่า")` returns the text for the current language;
 * `pick(text)` does the same for a `{ en, th }` object kept outside the component.
 */
export function useI18n() {
    const lang = useLang();
    return {
        lang,
        t: (en: string, th: string) => (lang === "th" ? th : en),
        pick: (text: Text) => text[lang],
        /** Locale for dates (th-TH shows the Buddhist year, as Thai readers expect) */
        locale: lang === "th" ? "th-TH" : "en-US",
    };
}

/** "1h 20m" / "1 ชม. 20 นาที" */
export function formatDuration(seconds: number, lang: Lang): string {
    const h = Math.floor(Math.max(0, seconds) / 3600);
    const m = Math.floor((Math.max(0, seconds) % 3600) / 60);
    if (lang === "th") {
        if (h > 0 && m > 0) return `${h} ชม. ${m} นาที`;
        if (h > 0) return `${h} ชม.`;
        return `${m} นาที`;
    }
    if (h > 0 && m > 0) return `${h}h ${m}m`;
    if (h > 0) return `${h}h`;
    return `${m}m`;
}
