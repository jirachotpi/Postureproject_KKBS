// Shared API settings and helpers for every page.

/** Backend URL. Override with NEXT_PUBLIC_API_BASE in frontend/.env.local. */
export const API_BASE = (process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8000").replace(/\/$/, "");

/**
 * "YYYY-MM-DD" for a date in the user's local time zone.
 * The backend keys each day by local date, so toISOString() (UTC) must not be
 * used: in Thailand (UTC+7) it returns yesterday's key before 07:00.
 */
export function toDateKey(d: Date = new Date()): string {
    const y = d.getFullYear();
    const m = String(d.getMonth() + 1).padStart(2, "0");
    const day = String(d.getDate()).padStart(2, "0");
    return `${y}-${m}-${day}`;
}

/** Local-midnight Date for a "YYYY-MM-DD" key. */
export function parseDateKey(key: string): Date {
    return new Date(key + "T00:00:00");
}

/** Date `n` days before today (local midnight). */
export function daysAgo(n: number): Date {
    const d = new Date();
    d.setHours(0, 0, 0, 0);
    d.setDate(d.getDate() - n);
    return d;
}

export interface Health {
    status: string;
    camera: { source: string | null; online: boolean; last_frame_at: number | null };
    storage: "mongodb" | "json";
    is_calibrated: boolean;
}
