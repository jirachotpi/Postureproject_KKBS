// Shared API settings and helpers for every page.

import { DEMO_MODE, demoFetch } from "./demo";

/**
 * Backend URL.
 * - `npm run build`: "" (same origin). The backend serves the built dashboard itself,
 *   so the API is always on the server the page came from, whatever PORT it uses.
 * - `npm run dev`: the dev server runs on port 3000, so the API is at
 *   http://localhost:8000; override with NEXT_PUBLIC_API_BASE in frontend/.env.local.
 */
export const API_BASE = (
    process.env.NODE_ENV === "development"
        ? process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8000"
        : ""
).replace(/\/$/, "");

/** API_BASE for messages shown to the user ("" would read as nothing). */
export const API_LABEL = DEMO_MODE ? "demo data" : API_BASE || "this server";

/** fetch() for a backend route. In demo mode the route is answered in the browser (lib/demo.ts). */
export function apiFetch(path: string, init?: RequestInit): Promise<Response> {
    return DEMO_MODE ? demoFetch(path, init) : fetch(`${API_BASE}${path}`, init);
}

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

/**
 * Thrown when something answers at API_BASE but it is not the NangTrong backend
 * (an HTTP error, or JSON of the wrong shape). Another local app may hold port 8000.
 * A network failure (nothing listening) stays a plain TypeError from fetch.
 */
export class BackendMismatchError extends Error {
    name = "BackendMismatchError";
}

/** GET a backend endpoint and check the response before any page trusts it. */
export async function getJson<T>(path: string, isValid: (data: unknown) => boolean, init?: RequestInit): Promise<T> {
    const res = await apiFetch(path, { cache: "no-store", ...init });
    if (!res.ok) throw new BackendMismatchError(`${path} returned HTTP ${res.status}`);
    const data: unknown = await res.json().catch(() => undefined);
    if (!isValid(data)) throw new BackendMismatchError(`${path} returned an unexpected response`);
    return data as T;
}

const isRecord = (d: unknown): d is Record<string, unknown> =>
    typeof d === "object" && d !== null && !Array.isArray(d);

export const isHealth = (d: unknown) =>
    isRecord(d) && isRecord(d.camera) && typeof d.camera.online === "boolean";

export const isStatus = (d: unknown) =>
    isRecord(d) && typeof d.state === "string" && typeof d.risk_score === "number";

/** { "YYYY-MM-DD": {...}, ... }; an empty object is a valid (new) history. */
export const isHistory = (d: unknown) =>
    isRecord(d) && Object.entries(d).every(([k, v]) => /^\d{4}-\d{2}-\d{2}$/.test(k) && isRecord(v));

export const isTodayStats = (d: unknown) =>
    isRecord(d) && typeof d.total_sitting_seconds === "number" && isRecord(d.states);

export interface Health {
    status: string;
    camera: { source: string | null; online: boolean; last_frame_at: number | null };
    storage: "mongodb" | "json";
    is_calibrated: boolean;
}
