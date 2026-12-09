// Posture alerts: when to alert, the alert sound and the desktop notification.

export const APP_TITLE = "NangTrong – Posture Monitor";

export type AlertLevel = "BAD" | "CRITICAL";

/** The /status fields that decide whether to alert. */
export interface AlertInput {
    state: string;
    is_calibrating?: boolean;
    is_standing?: boolean;
    camera_online?: boolean;
}

export interface AlertTracker {
    /** Highest level already alerted in the current stretch of poor posture */
    level: AlertLevel | null;
    lastAlertAt: number;
}

export const NEW_TRACKER: AlertTracker = { level: null, lastAlertAt: 0 };

/** BAD or CRITICAL while someone is actually sitting in view; null otherwise. */
export function activeLevel(s: AlertInput): AlertLevel | null {
    if (!s.camera_online || s.is_calibrating || s.is_standing) return null;
    return s.state === "BAD" || s.state === "CRITICAL" ? s.state : null;
}

/**
 * Alert once when poor posture reaches BAD, again when it escalates to CRITICAL,
 * then every `repeatMs` while it lasts. Sitting well (GOOD) or leaving ends the
 * stretch; WARNING does not, so hovering around the BAD line does not re-alert.
 */
export function nextAlert(
    tracker: AlertTracker, s: AlertInput, now: number, repeatMs: number,
): { alert: AlertLevel | null; tracker: AlertTracker } {
    const level = activeLevel(s);
    if (!level) {
        const ended = s.state === "GOOD" || !s.camera_online || !!s.is_standing;
        return { alert: null, tracker: ended ? NEW_TRACKER : tracker };
    }
    const escalated = level === "CRITICAL" && tracker.level !== "CRITICAL";
    const due = now - tracker.lastAlertAt >= repeatMs;
    if (tracker.level === null || escalated || due) {
        return { alert: level, tracker: { level: escalated || !tracker.level ? level : tracker.level, lastAlertAt: now } };
    }
    return { alert: null, tracker };
}

export const ALERT_TEXT: Record<AlertLevel, { title: string; body: string; tab: string }> = {
    BAD: {
        title: "Poor posture",
        body: "You have been sitting in a poor posture for a while. Sit back and straighten up. / นั่งผิดท่ามาสักพักแล้ว ลองนั่งหลังตรง",
        tab: "Poor posture",
    },
    CRITICAL: {
        title: "Time for a break",
        body: "Poor posture for over a minute. Stand up and stretch. / นั่งผิดท่านานแล้ว ลุกขึ้นยืดเส้นสักครู่",
        tab: "Take a break",
    },
};

// ─── Sound ────────────────────────────────────────────────────────────────────
// Browsers only let a page play sound after the user has interacted with it,
// so the context is created on the first click or key press (see unlockAudio).
let audioCtx: AudioContext | null = null;

export function unlockAudio(): void {
    try {
        audioCtx ??= new AudioContext();
        if (audioCtx.state === "suspended") void audioCtx.resume();
    } catch { /* no Web Audio */ }
}

/** Two short beeps for BAD, three for CRITICAL. Returns false when the browser blocks sound. */
export function playAlertSound(level: AlertLevel): boolean {
    unlockAudio();
    const ctx = audioCtx;
    if (!ctx || ctx.state !== "running") return false;
    const beeps = level === "CRITICAL" ? 3 : 2;
    const start = ctx.currentTime + 0.02;
    for (let i = 0; i < beeps; i++) {
        const t = start + i * 0.22;
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "sine";
        osc.frequency.value = level === "CRITICAL" ? 988 : 880;
        // Short fade in and out so the beep does not click
        gain.gain.setValueAtTime(0, t);
        gain.gain.linearRampToValueAtTime(0.2, t + 0.01);
        gain.gain.setValueAtTime(0.2, t + 0.13);
        gain.gain.linearRampToValueAtTime(0, t + 0.15);
        osc.connect(gain).connect(ctx.destination);
        osc.start(t);
        osc.stop(t + 0.16);
    }
    return true;
}

// ─── Notification ─────────────────────────────────────────────────────────────
export function notificationsSupported(): boolean {
    // Missing on plain-http pages other than localhost (not a secure context)
    return typeof window !== "undefined" && "Notification" in window;
}

export function showAlertNotification(level: AlertLevel): boolean {
    if (!notificationsSupported() || Notification.permission !== "granted") return false;
    const text = ALERT_TEXT[level];
    try {
        // Same tag: a new alert replaces the previous one instead of stacking up
        const n = new Notification(text.title, { body: text.body, tag: "nangtrong-posture", icon: "/favicon.ico" });
        n.onclick = () => { window.focus(); n.close(); };
        return true;
    } catch {
        return false;
    }
}
