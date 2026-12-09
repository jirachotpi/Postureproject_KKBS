"use client";
import { useState, useEffect, useCallback } from "react";

import { API_BASE, API_LABEL, getJson, isStatus } from "../lib/api";
import { notificationsSupported, playAlertSound, showAlertNotification } from "../lib/alerts";
import { useI18n, type Text } from "../lib/i18n";
import { DEFAULT_SETTINGS, loadSettings, saveSettings, type Settings } from "../lib/preferences";
import { Badge, Banner, Button, Card, CardHeader, PageHeader, ProgressBar, Spinner, TONE, cx } from "../components/ui";
import { IconAlert, IconBell, IconCamera, IconCheck, IconInfo, IconSave, IconSliders, IconTarget, IconVolume } from "../components/icons";

// ─── Controls ─────────────────────────────────────────────────────────────────
function Toggle({ checked, onChange, label, disabled }: {
    checked: boolean; onChange: (v: boolean) => void; label: string; disabled?: boolean;
}) {
    return (
        <button
            type="button"
            role="switch"
            aria-checked={checked}
            aria-label={label}
            disabled={disabled}
            onClick={() => onChange(!checked)}
            className={cx(
                "relative h-6 w-11 shrink-0 cursor-pointer rounded-full transition-colors duration-200 disabled:cursor-not-allowed disabled:opacity-40",
                checked ? "bg-accent" : "bg-line-strong",
            )}
        >
            <span className={cx("absolute left-0.5 top-0.5 h-5 w-5 rounded-full bg-white shadow transition-transform duration-200", checked && "translate-x-5")} />
        </button>
    );
}

function Slider({ id, value, min, max, step, onChange, label, unit, format }: {
    id: string; value: number; min: number; max: number; step: number;
    onChange: (v: number) => void; label: string; unit: string; format?: (v: number) => string;
}) {
    const fmt = (v: number) => (format ? format(v) : `${v}`);
    return (
        <div className="py-4 first:pt-0">
            <div className="mb-3 flex items-center justify-between gap-3">
                <label htmlFor={id} className="text-sm font-medium text-fg">{label}</label>
                <span className="rounded-md border border-line-strong bg-surface-2 px-2 py-0.5 font-mono text-xs text-fg tabular-nums">
                    {fmt(value)}{unit}
                </span>
            </div>
            <input id={id} type="range" min={min} max={max} step={step} value={value}
                onChange={e => onChange(Number(e.target.value))}
                className="h-2 w-full cursor-pointer accent-accent" />
            <div className="mt-1.5 flex justify-between font-mono text-[11px] text-subtle tabular-nums">
                <span>{fmt(min)}{unit}</span><span>{fmt(max)}{unit}</span>
            </div>
        </div>
    );
}

/** Grid of mutually exclusive option buttons. */
function OptionGrid<T extends string | number>({ options, value, onChange, label, render }: {
    options: readonly T[]; value: T; onChange: (v: T) => void; label: string; render: (v: T) => string;
}) {
    return (
        <div role="group" aria-label={label} className="grid grid-cols-4 gap-2">
            {options.map(o => {
                const active = o === value;
                return (
                    <button key={String(o)} type="button" aria-pressed={active} onClick={() => onChange(o)}
                        className={cx(
                            "h-10 cursor-pointer rounded-lg border font-mono text-sm transition-colors duration-150",
                            active ? "border-accent/60 bg-accent/10 text-accent" : "border-line bg-surface-2 text-muted hover:border-line-strong hover:text-fg",
                        )}>
                        {render(o)}
                    </button>
                );
            })}
        </div>
    );
}

function Hint({ children }: { children: React.ReactNode }) {
    return (
        <div className="flex gap-2.5 rounded-lg border border-line bg-bg/40 px-3.5 py-3 text-xs leading-relaxed text-muted">
            <IconInfo className="mt-px h-4 w-4 shrink-0 text-subtle" />
            <div>{children}</div>
        </div>
    );
}

function SettingRow({ icon, title, sub, control }: { icon: React.ReactNode; title: string; sub: React.ReactNode; control: React.ReactNode }) {
    return (
        <div className="flex items-center justify-between gap-4 py-4 first:pt-0">
            <div className="flex min-w-0 items-start gap-3">
                <span className="mt-0.5 text-subtle">{icon}</span>
                <div className="min-w-0">
                    <p className="text-sm font-medium text-fg">{title}</p>
                    <p className="mt-0.5 text-xs text-subtle">{sub}</p>
                </div>
            </div>
            {control}
        </div>
    );
}

// ─── Main Page ────────────────────────────────────────────────────────────────
export default function SettingsPage() {
    const { t, pick } = useI18n();
    const [settings, setSettings] = useState<Settings>(DEFAULT_SETTINGS);
    const [calibStatus, setCalibStatus] = useState<{ is_calibrated: boolean } | null>(null);
    const [calibrating, setCalibrating] = useState(false);
    const [calibProgress, setCalibProgress] = useState(0);
    const [notifyPerm, setNotifyPerm] = useState<NotificationPermission | "unsupported">("default");
    // Messages are kept in both languages so they follow a language switch
    const [testMsg, setTestMsg] = useState<Text[] | null>(null);
    // "saved": stored locally and accepted by the backend; "local": the backend could not be reached
    const [saveResult, setSaveResult] = useState<"saved" | "local" | null>(null);
    const [backendOnline, setBackendOnline] = useState<boolean | null>(null);
    const [cameraMsg, setCameraMsg] = useState<{ ok: boolean; text: Text } | null>(null);
    const [cameraInput, setCameraInput] = useState("0");

    useEffect(() => {
        // 1. Load local UI-only settings (notify, sounds, etc)
        // localStorage only exists in the browser, so it is read after mount
        const s = loadSettings();
        // eslint-disable-next-line react-hooks/set-state-in-effect
        setSettings(s);
        setCameraInput(s.cameraSource === "custom" ? s.cameraCustomUrl : s.cameraSource);

        setNotifyPerm(notificationsSupported() ? Notification.permission : "unsupported");

        // 2. Sync with backend settings (thresholds, camera)
        async function syncSettings() {
            try {
                const [statusRes, settingsRes] = await Promise.all([
                    fetch(`${API_BASE}/status`),
                    fetch(`${API_BASE}/settings`)
                ]);

                if (statusRes.ok) {
                    const status = await statusRes.json();
                    setCalibStatus({ is_calibrated: status.is_calibrated });
                }

                if (settingsRes.ok) {
                    const beSettings = await settingsRes.json();
                    setSettings(prev => ({
                        ...prev,
                        slumpThreshold: beSettings.slump_threshold ?? prev.slumpThreshold,
                        fhpThreshold: beSettings.fhp_threshold ?? prev.fhpThreshold,
                        cameraSource: beSettings.camera_source === "custom" || !["0", "1", "2", "3"].includes(beSettings.camera_source) ? "custom" : beSettings.camera_source,
                        cameraCustomUrl: beSettings.camera_source === "custom" || !["0", "1", "2", "3"].includes(beSettings.camera_source) ? beSettings.camera_source : prev.cameraCustomUrl
                    }));
                    if (beSettings.camera_source) {
                        setCameraInput(beSettings.camera_source);
                    }
                }
                setBackendOnline(statusRes.ok && settingsRes.ok);
            } catch {
                // Backend not running: keep the locally saved values and show the offline banner.
                // No console.error here: Next.js dev turns that into an error overlay.
                setBackendOnline(false);
            }
        }
        syncSettings();
    }, []);

    const update = useCallback(<K extends keyof Settings>(key: K, val: Settings[K]) => {
        setSettings(prev => ({ ...prev, [key]: val }));
    }, []);

    const handleSave = async () => {
        // Save UI settings to localStorage
        saveSettings(settings);

        // Push thresholds to backend
        let accepted = false;
        try {
            const res = await fetch(`${API_BASE}/settings`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    slump_threshold: settings.slumpThreshold,
                    fhp_threshold: settings.fhpThreshold
                })
            });
            accepted = res.ok;
        } catch { /* offline: reported through saveResult */ }

        setBackendOnline(accepted);
        setSaveResult(accepted ? "saved" : "local");
        setTimeout(() => setSaveResult(null), 3500);
    };

    const handleRequestNotify = async () => {
        if (!notificationsSupported()) return;
        const perm = await Notification.requestPermission();
        setNotifyPerm(perm);
        if (perm === "granted") update("browserNotify", true);
    };

    // Plays the alert as it would arrive, using the options on screen (saved or not)
    const handleTestAlert = () => {
        const parts: Text[] = [];
        if (settings.soundAlert) parts.push(playAlertSound("BAD")
            ? { en: "Sound played.", th: "เล่นเสียงแล้ว" }
            : { en: "The browser blocked the sound.", th: "เบราว์เซอร์บล็อกเสียง" });
        if (settings.browserNotify) parts.push(showAlertNotification("BAD")
            ? { en: "Notification sent.", th: "ส่งการแจ้งเตือนแล้ว" }
            : { en: "The notification could not be shown.", th: "แสดงการแจ้งเตือนไม่ได้" });
        setTestMsg(parts.length ? parts : [{ en: "Sound and notifications are both off.", th: "ปิดทั้งเสียงและการแจ้งเตือนอยู่" }]);
    };

    const handleCalibrate = async () => {
        setCalibrating(true);
        setCalibProgress(0);
        try { await fetch(`${API_BASE}/calibrate`, { method: "POST" }); } catch {/* offline */ }
        const interval = setInterval(() => {
            setCalibProgress(p => {
                if (p >= 100) { clearInterval(interval); return 100; }
                return p + (100 / 50);
            });
        }, 100);
        setTimeout(() => {
            setCalibrating(false);
            getJson<{ is_calibrated: boolean }>("/status", isStatus)
                .then(d => setCalibStatus({ is_calibrated: d.is_calibrated })).catch(() => { });
        }, 5500);
    };

    const handleCameraApply = async () => {
        const input = cameraInput.trim();
        const isIndex = ["0", "1", "2", "3"].includes(input);

        // Push camera change to backend; "Active" only changes once the backend accepts it
        try {
            const res = await fetch(`${API_BASE}/camera`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ source: input })
            });
            if (res.ok) {
                update("cameraSource", isIndex ? input : "custom");
                update("cameraCustomUrl", isIndex ? "" : input);
                setCameraMsg({ ok: true, text: { en: "Camera switched. The feed reconnects in a few seconds.", th: "เปลี่ยนกล้องแล้ว ภาพจะกลับมาในไม่กี่วินาที" } });
            } else {
                setCameraMsg({ ok: false, text: res.status === 422
                    ? { en: "Use a camera index (0–99) or an http://, https:// or rtsp:// stream URL.",
                        th: "ใช้เลขกล้อง (0–99) หรือ URL ที่ขึ้นต้นด้วย http://, https:// หรือ rtsp://" }
                    : { en: `The backend rejected this source (HTTP ${res.status}).`, th: `backend ไม่รับแหล่งกล้องนี้ (HTTP ${res.status})` } });
            }
        } catch {
            setCameraMsg({ ok: false, text: { en: "Backend offline: the camera was not changed.", th: "backend ไม่ทำงาน จึงยังไม่ได้เปลี่ยนกล้อง" } });
        }
    };

    const notifyStatus = notifyPerm === "granted"
        ? { color: TONE.good, text: t("Permission granted", "อนุญาตแล้ว") }
        : notifyPerm === "denied"
            ? { color: TONE.crit, text: t("Blocked in browser", "ถูกบล็อกในเบราว์เซอร์") }
            : notifyPerm === "unsupported"
                ? { color: TONE.idle, text: t("Needs http://localhost or https", "ต้องเปิดผ่าน http://localhost หรือ https") }
                : { color: TONE.idle, text: t("Permission required", "ยังไม่ได้อนุญาต") };

    return (
        <>
            <PageHeader
                title={t("Settings", "ตั้งค่า")}
                description={t("Fit the system to your body and desk: detection thresholds, alerts, camera and calibration.",
                    "ปรับระบบให้เข้ากับร่างกายและโต๊ะทำงานของคุณ ทั้งเกณฑ์การตรวจจับ การแจ้งเตือน กล้อง และการปรับเทียบ")}
                actions={
                    <Button onClick={handleSave}
                        style={saveResult ? { background: saveResult === "saved" ? TONE.good : TONE.warn } : undefined}>
                        {saveResult === "saved" ? <IconCheck /> : saveResult === "local" ? <IconAlert /> : <IconSave />}
                        <span aria-live="polite">
                            {saveResult === "saved" ? t("Saved", "บันทึกแล้ว")
                                : saveResult === "local" ? t("Saved on this device only", "บันทึกไว้ในเครื่องนี้เท่านั้น")
                                : t("Save settings", "บันทึกการตั้งค่า")}
                        </span>
                    </Button>
                }
            />

            {backendOnline === false && (
                <Banner color={TONE.warn} icon={<IconAlert className="h-5 w-5" />} title={t("Backend offline", "backend ไม่ทำงาน")}>
                    {t("Showing the values saved on this device. Thresholds, camera and calibration need the backend at",
                        "กำลังแสดงค่าที่บันทึกไว้ในเครื่องนี้ เกณฑ์ กล้อง และการปรับเทียบต้องใช้ backend ที่")}{" "}
                    <code className="font-mono">{API_LABEL}</code>{" "}
                    {t("Start it and reload this page.", "เปิด backend แล้วโหลดหน้านี้ใหม่")}
                </Banner>
            )}

            <div className="grid gap-5 lg:grid-cols-2">
                {/* ── Posture sensitivity ── */}
                <Card className="p-5">
                    <CardHeader icon={<IconSliders />} title={t("Posture sensitivity", "ความไวในการตรวจจับ")}
                        description={t("When the monitor starts counting poor posture", "กำหนดว่าเมื่อไรจะเริ่มนับว่านั่งผิดท่า")} />
                    <div className="mt-5 divide-y divide-line">
                        <Slider id="slump" label={t("Slump angle threshold", "เกณฑ์มุมหลังค่อม")} value={settings.slumpThreshold}
                            min={5} max={30} step={1} unit="°" onChange={v => update("slumpThreshold", v)} />
                        <Slider id="fhp" label={t("Forward head posture ratio", "เกณฑ์อัตราส่วนคอยื่น")} value={settings.fhpThreshold}
                            min={0.05} max={0.50} step={0.01} unit="" format={v => v.toFixed(2)}
                            onChange={v => update("fhpThreshold", v)} />
                    </div>
                    <div className="mt-4">
                        <Hint>
                            {t("Warn when slump >", "เตือนเมื่อหลังค่อมเกิน")} <span className="font-mono text-fg">{settings.slumpThreshold}°</span>{" "}
                            {t("or FHP ratio >", "หรือคอยื่นเกิน")} <span className="font-mono text-fg">{settings.fhpThreshold.toFixed(2)}</span>.{" "}
                            {t("Lower values mean more sensitive detection. A calibration overrides these with values fitted to you.",
                                "ค่ายิ่งต่ำ ระบบยิ่งไว เมื่อปรับเทียบแล้ว ระบบจะใช้ค่าที่ตั้งให้เข้ากับร่างกายของคุณแทน")}
                        </Hint>
                    </div>
                </Card>

                {/* ── Notifications ── */}
                <Card className="p-5">
                    <CardHeader icon={<IconBell />} title={t("Notifications", "การแจ้งเตือน")}
                        description={t("How you hear about poor posture", "วิธีบอกให้รู้เมื่อนั่งผิดท่า")} />
                    <div className="mt-5 divide-y divide-line">
                        <SettingRow icon={<IconBell />} title={t("Desktop notifications", "แจ้งเตือนบนเดสก์ท็อป")}
                            sub={<span style={{ color: notifyStatus.color }}>{notifyStatus.text}</span>}
                            control={notifyPerm === "granted"
                                ? <Toggle checked={settings.browserNotify} onChange={v => update("browserNotify", v)} label={t("Desktop notifications", "แจ้งเตือนบนเดสก์ท็อป")} />
                                : <Button size="sm" variant="secondary" onClick={handleRequestNotify} disabled={notifyPerm === "denied" || notifyPerm === "unsupported"}>{t("Enable", "อนุญาต")}</Button>} />
                        <SettingRow icon={<IconVolume />} title={t("Sound alert", "เสียงเตือน")}
                            sub={t("Beeps when posture reaches Bad or Critical", "ส่งเสียงเมื่อถึงระดับผิดท่าหรือผิดท่ามาก")}
                            control={<Toggle checked={settings.soundAlert} onChange={v => update("soundAlert", v)} label={t("Sound alert", "เสียงเตือน")} />} />
                        <div className="pt-4">
                            <p className="mb-3 text-sm font-medium text-fg">{t("Alert repeat interval", "เตือนซ้ำทุก")}</p>
                            <OptionGrid label={t("Alert repeat interval", "เตือนซ้ำทุก")} options={[5, 10, 15, 30] as const}
                                value={settings.alertIntervalMin as 5 | 10 | 15 | 30}
                                onChange={m => update("alertIntervalMin", m)} render={m => t(`${m} min`, `${m} นาที`)} />
                            <p className="mt-3 text-xs text-subtle">
                                {t(`Re-alert every ${settings.alertIntervalMin} minutes while bad posture persists.`,
                                    `เตือนซ้ำทุก ${settings.alertIntervalMin} นาที ตราบที่ยังนั่งผิดท่าอยู่`)}
                            </p>
                        </div>
                    </div>
                    <div className="mt-4 space-y-3">
                        <div className="flex flex-wrap items-center gap-3">
                            <Button size="sm" variant="secondary" onClick={handleTestAlert}>
                                <IconVolume /> {t("Test alert", "ทดสอบการแจ้งเตือน")}
                            </Button>
                            {testMsg && <p className="text-xs text-muted" role="status">{testMsg.map(pick).join(" ")}</p>}
                        </div>
                        <Hint>
                            {t("Alerts come when posture reaches Bad, again at Critical, then at this interval. They work while a NangTrong tab is open, even in the background (a background tab may check only once a minute). Browsers allow sound only after you click on the page once. Press Save to keep changes.",
                                "ระบบจะเตือนเมื่อถึงระดับผิดท่า เตือนอีกครั้งเมื่อถึงผิดท่ามาก แล้วเตือนซ้ำตามช่วงเวลานี้ ทำงานตราบที่เปิดแท็บ NangTrong ไว้ แม้อยู่เบื้องหลัง (แท็บเบื้องหลังอาจตรวจแค่นาทีละครั้ง) เบราว์เซอร์จะเล่นเสียงได้หลังจากคลิกบนหน้าเว็บอย่างน้อยหนึ่งครั้ง กดบันทึกเพื่อเก็บการเปลี่ยนแปลง")}
                        </Hint>
                    </div>
                </Card>

                {/* ── Camera source ── */}
                <Card className="p-5">
                    <CardHeader icon={<IconCamera />} title={t("Camera source", "แหล่งกล้อง")}
                        description={t("Pick a camera, or enter an IP camera / DroidCam URL", "เลือกกล้อง หรือใส่ URL ของ IP camera / DroidCam")} />
                    <div className="mt-5 space-y-5">
                        <div>
                            <p className="mb-2.5 text-xs font-medium text-muted">{t("Camera on this computer", "กล้องในเครื่องนี้")}</p>
                            <OptionGrid label={t("Camera on this computer", "กล้องในเครื่องนี้")} options={["0", "1", "2", "3"] as const}
                                value={cameraInput as "0" | "1" | "2" | "3"} onChange={setCameraInput} render={i => i} />
                        </div>
                        <div>
                            <label htmlFor="camera-url" className="mb-2.5 block text-xs font-medium text-muted">{t("Or an IP camera / DroidCam URL", "หรือ URL ของ IP camera / DroidCam")}</label>
                            <div className="flex gap-2">
                                <input id="camera-url" type="text" value={cameraInput} onChange={e => setCameraInput(e.target.value)}
                                    placeholder="http://192.168.x.x:4747/video" spellCheck={false}
                                    className="h-10 min-w-0 flex-1 rounded-lg border border-line-strong bg-surface-2 px-3 font-mono text-sm text-fg transition-colors placeholder:text-subtle focus:border-accent/70" />
                                <Button onClick={handleCameraApply} disabled={!cameraInput.trim()}>{t("Apply", "ใช้กล้องนี้")}</Button>
                            </div>
                            {cameraMsg && (
                                <p className="mt-2 flex items-center gap-1.5 text-xs" role="status"
                                    style={{ color: cameraMsg.ok ? TONE.good : TONE.warn }}>
                                    {cameraMsg.ok ? <IconCheck className="h-3.5 w-3.5" /> : <IconAlert className="h-3.5 w-3.5" />}
                                    {pick(cameraMsg.text)}
                                </p>
                            )}
                        </div>
                        <div className="flex items-center gap-2.5 rounded-lg border border-line bg-bg/40 px-3.5 py-3 text-xs">
                            <span className="h-2 w-2 shrink-0 rounded-full bg-info" aria-hidden="true" />
                            <span className="text-muted">{t("Active:", "ใช้อยู่:")}</span>
                            <span className="truncate font-mono text-fg">
                                {settings.cameraSource === "custom" ? settings.cameraCustomUrl || "—" : t(`camera ${settings.cameraSource}`, `กล้องตัวที่ ${settings.cameraSource}`)}
                            </span>
                        </div>
                    </div>
                </Card>

                {/* ── Calibration ── */}
                <Card className="p-5">
                    <CardHeader icon={<IconTarget />} title={t("Calibration", "การปรับเทียบ")}
                        description={t("Your recorded body baseline", "ค่ามาตรฐานร่างกายที่บันทึกไว้")}
                        action={<Badge dot color={calibStatus === null ? TONE.idle : calibStatus.is_calibrated ? TONE.good : TONE.warn}>
                            {calibStatus === null ? t("Offline", "ออฟไลน์") : calibStatus.is_calibrated ? t("Calibrated", "ปรับเทียบแล้ว") : t("Not calibrated", "ยังไม่ได้ปรับเทียบ")}
                        </Badge>} />
                    <div className="mt-5 space-y-4">
                        <p className="text-sm text-muted">
                            {calibStatus === null
                                ? <>{t("Cannot reach the backend at", "เชื่อมต่อ backend ที่")} <code className="font-mono text-fg">{API_LABEL}</code>{t(".", " ไม่ได้")}</>
                                : calibStatus.is_calibrated
                                    ? t("Your body baseline is recorded and the thresholds are personalised.", "บันทึกค่ามาตรฐานร่างกายแล้ว เกณฑ์ถูกปรับให้เข้ากับคุณ")
                                    : t("Run a calibration so the thresholds fit your body instead of the defaults.", "ปรับเทียบเพื่อให้เกณฑ์เข้ากับร่างกายของคุณแทนค่าเริ่มต้น")}
                        </p>

                        {calibrating && (
                            <div className="space-y-2" aria-live="polite">
                                <div className="flex justify-between text-xs">
                                    <span className="text-muted">{t("Sit straight and stay still…", "นั่งหลังตรงและนิ่งไว้…")}</span>
                                    <span className="font-mono text-accent tabular-nums">{Math.round(calibProgress)}%</span>
                                </div>
                                <ProgressBar value={calibProgress} label={t("Calibration progress", "ความคืบหน้าการปรับเทียบ")} />
                            </div>
                        )}

                        <Button className="w-full" onClick={handleCalibrate} disabled={calibrating || calibStatus === null}>
                            {calibrating ? <Spinner /> : <IconTarget />}
                            {calibrating ? t("Calibrating…", "กำลังปรับเทียบ…") : t("Start calibration", "เริ่มปรับเทียบ")}
                        </Button>

                        <Hint>
                            {t("Sit side-on to the camera in your best upright posture, head neutral and back straight, then press Start. The system records your baseline over 5 seconds.",
                                "หันด้านข้างให้กล้อง นั่งหลังตรงในท่าที่ดีที่สุด ศีรษะตรง แล้วกดเริ่ม ระบบจะบันทึกค่ามาตรฐานของคุณภายใน 5 วินาที")}
                        </Hint>
                    </div>
                </Card>
            </div>
        </>
    );
}
