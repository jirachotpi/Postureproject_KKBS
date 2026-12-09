"use client";
// First-run checklist on the Dashboard. Each step is checked against live data
// from /status, so it shows what is actually wrong rather than generic advice.

import Link from "next/link";
import { useSyncExternalStore } from "react";

import { notificationsSupported } from "../lib/alerts";
import { useI18n } from "../lib/i18n";
import { loadSettings } from "../lib/preferences";
import { Badge, Button, Card, CardHeader, Spinner, TONE, alpha, cx } from "./ui";
import { IconCheck, IconTarget } from "./icons";

export interface GuideStatus {
    state: string;
    is_calibrated: boolean;
    is_calibrating?: boolean;
    camera_online?: boolean;
    camera_side_on?: boolean;
}

// ─── Hidden flag (localStorage) ───────────────────────────────────────────────
const HIDDEN_KEY = "setup_guide_hidden";
const hiddenListeners = new Set<() => void>();

function readHidden(): boolean {
    try { return localStorage.getItem(HIDDEN_KEY) === "1"; } catch { return false; }
}

function setHidden(hidden: boolean) {
    try {
        if (hidden) localStorage.setItem(HIDDEN_KEY, "1");
        else localStorage.removeItem(HIDDEN_KEY);
    } catch { /* private mode */ }
    hiddenListeners.forEach(fn => fn());
}

function subscribeHidden(fn: () => void) {
    hiddenListeners.add(fn);
    return () => { hiddenListeners.delete(fn); };
}

/** Whether the user closed the guide. Server render: hidden, so nothing flashes before the data arrives. */
export function useGuideHidden(): [boolean, (hidden: boolean) => void] {
    return [useSyncExternalStore(subscribeHidden, readHidden, () => true), setHidden];
}

/** All four steps done: the guide has nothing left to show. Browser only. */
export function guideComplete(status: GuideStatus): boolean {
    const alertsOn = notificationsSupported() && Notification.permission === "granted" && loadSettings().browserNotify;
    return status.camera_online !== false && status.is_calibrated && alertsOn;
}

// ─── Steps ────────────────────────────────────────────────────────────────────
function Step({ n, done, title, tag, children, action }: {
    n: number; done: boolean; title: string; tag?: string; children: React.ReactNode; action?: React.ReactNode;
}) {
    return (
        <li className="flex gap-3.5 py-4 first:pt-0 last:pb-0">
            <span
                className={cx("grid h-7 w-7 shrink-0 place-items-center rounded-full text-xs font-semibold",
                    done ? "text-white" : "border border-line-strong text-muted")}
                style={done ? { background: TONE.good } : undefined}
                aria-hidden="true"
            >
                {done ? <IconCheck className="h-4 w-4" /> : n}
            </span>
            <div className="min-w-0 flex-1">
                <p className="flex flex-wrap items-center gap-2">
                    <span className={cx("text-sm font-medium", done ? "text-muted line-through decoration-line-strong" : "text-fg")}>{title}</span>
                    {tag && <Badge>{tag}</Badge>}
                </p>
                <div className="mt-1 text-xs leading-relaxed text-subtle">{children}</div>
                {action && !done && <div className="mt-2.5">{action}</div>}
            </div>
        </li>
    );
}

export default function SetupGuide({ status, calibrating, onCalibrate, onHide }: {
    status: GuideStatus; calibrating: boolean; onCalibrate: () => void; onHide: () => void;
}) {
    const { t } = useI18n();

    const cameraOk = status.camera_online !== false;
    const seen = cameraOk && !["NO_PERSON", "TRACKING", "AWAY"].includes(status.state);
    const positionOk = seen && status.camera_side_on !== false;
    const calibrated = status.is_calibrated;
    // Only rendered in the browser (after /status answers), so reading settings here is safe
    const alertsOn = notificationsSupported() && Notification.permission === "granted" && loadSettings().browserNotify;
    const doneCount = [cameraOk, positionOk, calibrated, alertsOn].filter(Boolean).length;

    const positionNow = !cameraOk ? null
        : status.state === "NO_PERSON" ? t("No one in view yet.", "ยังไม่เห็นใครในภาพ")
        : status.state === "TRACKING" ? t("Looking for your ear, shoulder and hip…", "กำลังหาหู ไหล่ และสะโพกของคุณ…")
        : status.state === "AWAY" ? t("Sit down to continue.", "นั่งลงเพื่อทำขั้นต่อไป")
        : status.camera_side_on === false ? t("The camera sees you at an angle: turn the camera or your chair.", "กล้องมองเห็นคุณแบบเฉียง ให้หมุนกล้องหรือเก้าอี้")
        : null;

    const settingsLink = (label: string) => (
        <Link href="/settings" className="inline-flex h-8 items-center rounded-lg border border-line-strong bg-surface-2 px-3 text-xs font-medium text-fg transition-colors hover:border-accent/60">
            {label}
        </Link>
    );

    return (
        <Card className="mb-5 p-5">
            <CardHeader
                icon={<IconTarget />}
                title={t("Get started", "เริ่มต้นใช้งาน")}
                description={t(`${doneCount} of 4 steps done. Takes about a minute.`, `เสร็จแล้ว ${doneCount} จาก 4 ขั้น ใช้เวลาประมาณหนึ่งนาที`)}
                action={<Button variant="secondary" size="sm" onClick={onHide}>{t("Hide", "ซ่อน")}</Button>}
            />
            <div className="mt-3 h-1.5 overflow-hidden rounded-full" style={{ background: alpha(TONE.good, 15) }}
                role="progressbar" aria-valuemin={0} aria-valuemax={4} aria-valuenow={doneCount}
                aria-label={t("Setup progress", "ความคืบหน้าการตั้งค่า")}>
                <div className="h-full rounded-full transition-[width] duration-500" style={{ width: `${doneCount * 25}%`, background: TONE.good }} />
            </div>

            <ol className="mt-5 divide-y divide-line">
                <Step n={1} done={cameraOk} title={t("Connect a camera", "เชื่อมต่อกล้อง")}
                    action={settingsLink(t("Choose a camera", "เลือกกล้อง"))}>
                    {cameraOk
                        ? t("The camera is sending pictures.", "กล้องส่งภาพเข้ามาแล้ว")
                        : t("No picture from the camera. Pick another camera, or enter a DroidCam / IP camera URL, in Settings.",
                            "ยังไม่ได้รับภาพจากกล้อง เลือกกล้องตัวอื่น หรือใส่ URL ของ DroidCam / IP camera ในหน้าตั้งค่า")}
                </Step>

                <Step n={2} done={positionOk} title={t("Place the camera beside you", "วางกล้องไว้ด้านข้าง")}>
                    {t("About 1–1.5 m away at shoulder height, so it sees your ear, shoulder and hip from exactly the side.",
                        "ห่างประมาณ 1–1.5 เมตร สูงระดับไหล่ ให้กล้องเห็นหู ไหล่ และสะโพกจากด้านข้างตรงๆ")}
                    {positionNow && <span className="mt-1 block font-medium" style={{ color: TONE.warn }}>{positionNow}</span>}
                </Step>

                <Step n={3} done={calibrated} title={t("Calibrate to your body", "ปรับเทียบกับร่างกายของคุณ")}
                    action={
                        <Button size="sm" onClick={onCalibrate} disabled={calibrating || !positionOk}>
                            {calibrating ? <Spinner /> : <IconTarget />}
                            {calibrating ? t("Calibrating…", "กำลังปรับเทียบ…") : t("Calibrate", "ปรับเทียบ")}
                        </Button>
                    }>
                    {t("Sit in your best upright posture, press Calibrate and hold still for 5 seconds. The thresholds then fit your body instead of the defaults.",
                        "นั่งหลังตรงในท่าที่ดีที่สุด กดปรับเทียบ แล้วนิ่งไว้ 5 วินาที ระบบจะตั้งเกณฑ์ให้เข้ากับร่างกายของคุณแทนค่าเริ่มต้น")}
                    {!positionOk && !calibrated && (
                        <span className="mt-1 block">{t("Finish step 2 first.", "ทำขั้นที่ 2 ให้เสร็จก่อน")}</span>
                    )}
                </Step>

                <Step n={4} done={alertsOn}
                    title={t("Turn on alerts", "เปิดการแจ้งเตือน")}
                    tag={t("Optional: sound is already on", "ไม่บังคับ: เสียงเตือนเปิดอยู่แล้ว")}
                    action={settingsLink(t("Open alert settings", "ไปที่การแจ้งเตือน"))}>
                    {t("Allow desktop notifications and try Test alert, so you hear about poor posture while working in other windows.",
                        "อนุญาตการแจ้งเตือนบนเดสก์ท็อปแล้วกดทดสอบ เพื่อให้รู้ตัวเมื่อนั่งผิดท่าระหว่างทำงานในหน้าต่างอื่น")}
                </Step>
            </ol>
        </Card>
    );
}
