// Demo mode: the dashboard runs without the backend or a camera, for the hosted demo.
// Turned on by NEXT_PUBLIC_DEMO_MODE=true at build time (next.config.ts sets it on Vercel).
// Every API route the pages call is answered here, in the same shape as backend/main.py.

export const DEMO_MODE = process.env.NEXT_PUBLIC_DEMO_MODE === "true";

type Scene = "good" | "warning" | "bad";

// Default thresholds of the engine (AdaptiveThresholds): [warn, crit]
const TH = { fhp: [0.29, 0.45], slump: [11, 40], arm: [44, 70], sym: [0.13, 0.22] } as const;
const WEIGHTS = { head: 30, spine: 35, arm: 20, shoulder: 15 } as const;

// Raw metric values per scene; the camera frames in public/demo were drawn from the same values
const SCENES: Record<Scene, { fhp: number; slump: number; arm: number; sym: number; elbow: number }> = {
    good: { fhp: 0.10, slump: 2.0, arm: 20, sym: 0.02, elbow: 98 },
    warning: { fhp: 0.33, slump: 17.0, arm: 24, sym: 0.03, elbow: 94 },
    bad: { fhp: 0.40, slump: 28.0, arm: 30, sym: 0.04, elbow: 90 },
};

/** One loop: sit well, start to slouch, slouch badly, sit up again. Seconds from the start of the loop. */
const TIMELINE: [number, Scene][] = [[0, "good"], [40, "warning"], [55, "bad"], [75, "good"]];
const LOOP_SEC = 80;
const STARTED = Date.now();

function currentScene(): Scene {
    const t = ((Date.now() - STARTED) / 1000) % LOOP_SEC;
    let scene: Scene = "good";
    for (const [at, s] of TIMELINE) if (t >= at) scene = s;
    return scene;
}

/** The engine's piecewise-linear score: 0-50 up to warn, 50-100 from warn to crit. */
function score(v: number, [w, c]: readonly [number, number]): number {
    v = Math.max(v, 0);
    return v <= w ? 50 * v / w : 50 + 50 * Math.min((v - w) / (c - w), 1);
}

const round = (v: number, d = 1) => Math.round(v * 10 ** d) / 10 ** d;
// Small wobble so the live numbers move like a real feed
const wobble = (v: number, pct = 0.04) => v * (1 + (Math.random() * 2 - 1) * pct);

/** Camera frame for the dashboard's feed in demo mode, matching the posture state on screen. */
export function demoFrameSrc(state: string | undefined): string {
    const scene: Scene = state === "WARNING" ? "warning" : state === "BAD" || state === "CRITICAL" ? "bad" : "good";
    return `/demo/frame-${scene}.jpg`;
}

// ─── State the demo can change ────────────────────────────────────────────────
const settings = { slump_threshold: 11, fhp_threshold: 0.29, camera_source: "0" };
let calibratingUntil = 0;

function status() {
    const scene = currentScene();
    const s = SCENES[scene];
    const fhp = wobble(s.fhp), slump = wobble(s.slump), arm = wobble(s.arm), sym = wobble(s.sym, 0.1);
    const scores = {
        head: score(fhp, TH.fhp), spine: score(slump, TH.slump),
        arm: score(arm, TH.arm), shoulder: score(sym, TH.sym),
    };
    const risk = Math.min(
        (Object.keys(WEIGHTS) as (keyof typeof WEIGHTS)[]).reduce((sum, k) => sum + scores[k] * WEIGHTS[k], 0) / 100, 100);
    const label = scene === "good" ? "GOOD" : scene === "warning" ? "WARNING" : "BAD";
    const metricState = (v: number) => (v <= 50 ? "GOOD" : label);
    return {
        state: label,
        risk_score: round(risk),
        metric_scores: Object.fromEntries(Object.entries(scores).map(([k, v]) => [k, round(v)])),
        metric_states: Object.fromEntries(Object.entries(scores).map(([k, v]) => [k, metricState(v)])),
        fhp_ratio: round(fhp, 3),
        slump_angle: round(slump),
        arm_raise_angle: round(arm),
        arm_elbow_angle: s.elbow,
        shoulder_sym: round(sym, 4),
        cva_angle: 0,
        camera_side_on: true,
        is_calibrated: true,
        is_calibrating: Date.now() < calibratingUntil,
        is_standing: false,
        camera_online: true,
    };
}

// ─── History: a month of generated days, the same every visit ─────────────────
function seeded(seed: number) {
    return () => {
        seed = (seed * 1664525 + 1013904223) % 4294967296;
        return seed / 4294967296;
    };
}

const dateKey = (d: Date) =>
    `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;

let historyCache: Record<string, ReturnType<typeof makeDay>> | null = null;

function makeDay(key: string, total: number, good: number) {
    const rest = 1 - good, warn = rest * 0.55, bad = rest * 0.33;
    const states = {
        GOOD: round(total * good), WARNING: round(total * warn),
        BAD: round(total * bad), CRITICAL: round(total * (rest - warn - bad)),
    };
    return {
        total_sitting_seconds: round(total),
        states,
        ergonomic_score: round(good * 100),
        breakdown: Object.fromEntries(Object.entries(states).map(([k, v]) => [k, round(v / total * 100)])),
        last_updated: `${key} 17:00:00`,
        _id: key,
    };
}

function history() {
    if (historyCache) return historyCache;
    const rand = seeded(7);
    const days: Record<string, ReturnType<typeof makeDay>> = {};
    const today = new Date();
    for (let back = 34; back >= 0; back--) {
        const d = new Date(today);
        d.setDate(today.getDate() - back);
        const r1 = rand(), r2 = rand();
        if (back > 12 && d.getDay() === 0) continue; // a few rest days early on
        const total = back ? 5.2 * 3600 * (0.75 + r1 * 0.4) : 2.6 * 3600;
        const good = Math.min(0.93, 0.52 + (34 - back) * 0.011 + (r2 * 0.12 - 0.06));
        days[dateKey(d)] = makeDay(dateKey(d), total, good);
    }
    return (historyCache = days);
}

// ─── Router ───────────────────────────────────────────────────────────────────
const json = (data: unknown, status = 200) =>
    new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });

function validCamera(source: string): boolean {
    if (/^\d{1,2}$/.test(source)) return true;
    try {
        const u = new URL(source);
        return ["http:", "https:", "rtsp:", "rtsps:"].includes(u.protocol) && !!u.hostname;
    } catch {
        return false;
    }
}

/** Answers an API request the way the backend would. */
export async function demoFetch(path: string, init?: RequestInit): Promise<Response> {
    const method = (init?.method ?? "GET").toUpperCase();
    const body = typeof init?.body === "string" ? JSON.parse(init.body) : {};

    switch (`${method} ${path}`) {
        case "GET /status":
            return json(status());
        case "GET /health":
            return json({ status: "ok", camera: { source: settings.camera_source, online: true, last_frame_at: null }, storage: "json", is_calibrated: true });
        case "GET /settings":
            return json(settings);
        case "POST /settings":
            if (typeof body.slump_threshold === "number") settings.slump_threshold = body.slump_threshold;
            if (typeof body.fhp_threshold === "number") settings.fhp_threshold = body.fhp_threshold;
            return json({ status: "ok", ...settings });
        case "POST /calibrate":
            calibratingUntil = Date.now() + 5000;
            return json({ status: "calibration started" });
        case "POST /camera":
            if (!validCamera(String(body.source ?? "").trim())) return json({ detail: "invalid camera source" }, 422);
            settings.camera_source = String(body.source).trim();
            return json({ status: "ok", source: settings.camera_source });
        case "GET /history":
            return json(history());
        case "GET /statistics": {
            const today = history()[dateKey(new Date())];
            return json({ _id: today._id, total_sitting_seconds: today.total_sitting_seconds, states: today.states, last_updated: today.last_updated });
        }
        default:
            return json({ detail: "Not Found" }, 404);
    }
}
