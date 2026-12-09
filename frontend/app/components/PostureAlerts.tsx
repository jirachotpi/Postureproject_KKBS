"use client";
// Watches /status on every page and alerts when posture stays poor:
// tab title, a beep and (if allowed) a desktop notification.
// Renders nothing. Works while any NangTrong tab is open.

import { useEffect, useRef } from "react";

import { getJson, isStatus } from "../lib/api";
import {
    ALERT_TEXT, APP_TITLE, NEW_TRACKER, activeLevel, nextAlert, playAlertSound,
    showAlertNotification, unlockAudio, type AlertInput, type AlertTracker,
} from "../lib/alerts";
import { readLang } from "../lib/i18n";
import { loadSettings } from "../lib/preferences";

const POLL_MS = 2000;

export default function PostureAlerts() {
    const tracker = useRef<AlertTracker>(NEW_TRACKER);

    useEffect(() => {
        // Sound needs one interaction with the page first (browser autoplay rules)
        const unlock = () => unlockAudio();
        window.addEventListener("pointerdown", unlock);
        window.addEventListener("keydown", unlock);

        let cancelled = false;
        const check = async () => {
            let status: AlertInput | null = null;
            try {
                status = await getJson<AlertInput>("/status", isStatus);
            } catch { /* backend offline: no alerts */ }
            if (cancelled) return;

            const level = status ? activeLevel(status) : null;
            const title = level ? `● ${ALERT_TEXT[level].tab[readLang()]} · NangTrong` : APP_TITLE;
            if (document.title !== title) document.title = title;
            if (!status) { tracker.current = NEW_TRACKER; return; }

            // Read on every check so a saved change in Settings applies at once
            const prefs = loadSettings();
            const result = nextAlert(tracker.current, status, Date.now(), prefs.alertIntervalMin * 60_000);
            tracker.current = result.tracker;
            if (!result.alert) return;

            if (prefs.soundAlert) playAlertSound(result.alert);
            // A focused page already shows the state; the notification is for when it is behind other windows
            if (prefs.browserNotify && !document.hasFocus()) showAlertNotification(result.alert);
        };

        check();
        const id = setInterval(check, POLL_MS);
        return () => {
            cancelled = true;
            clearInterval(id);
            window.removeEventListener("pointerdown", unlock);
            window.removeEventListener("keydown", unlock);
        };
    }, []);

    return null;
}
