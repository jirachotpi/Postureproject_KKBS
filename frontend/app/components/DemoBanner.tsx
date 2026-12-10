"use client";

// Shown on every page of the hosted demo (NEXT_PUBLIC_DEMO_MODE), so visitors know the data is simulated.

import { useI18n } from "../lib/i18n";
import { DEMO_MODE } from "../lib/demo";
import { IconInfo } from "./icons";
import { Banner, TONE } from "./ui";

const REPO_URL = "https://github.com/jirachotpi/Postureproject_KKBS";

export default function DemoBanner() {
    const { t } = useI18n();
    if (!DEMO_MODE) return null;
    return (
        <Banner color={TONE.info} icon={<IconInfo className="h-5 w-5" />}
            title={t("Live demo with simulated data", "เดโมจากข้อมูลจำลอง")}
            action={
                <a href={REPO_URL} target="_blank" rel="noopener noreferrer"
                    className="inline-flex h-9 shrink-0 items-center rounded-lg border border-line-strong bg-surface px-3 text-xs font-medium text-fg transition-colors hover:bg-surface-2">
                    {t("Run it with your webcam", "ใช้กับเว็บแคมของคุณ")}
                </a>
            }>
            {t("No camera or backend here: the feed and statistics are simulated, and posture slips every minute or so to show the alerts (click the page once to hear them). The real app runs on your computer and never sends video anywhere.",
                "หน้านี้ไม่ได้ใช้กล้องหรือ backend ภาพและสถิติเป็นข้อมูลจำลอง และท่านั่งจะเริ่มผิดทุกราวหนึ่งนาทีเพื่อแสดงการแจ้งเตือน (คลิกบนหน้าเว็บหนึ่งครั้งเพื่อให้ได้ยินเสียง) แอปจริงทำงานบนเครื่องของคุณและไม่ส่งภาพออกไปไหน")}
        </Banner>
    );
}
