"use client";
import { useState, useEffect, useRef } from "react";

import { getJson, isStatus } from "../lib/api";
import { useI18n, type Text } from "../lib/i18n";
import { Badge, Banner, Button, Card, PageHeader, Segmented, TONE, alpha, cx } from "../components/ui";
import { IconAlert, IconCheck, IconChevronDown, IconClock, IconPlay, IconRotate } from "../components/icons";

// ─── Exercise Data ────────────────────────────────────────────────────────────
interface Exercise {
    id: string;
    title: Text;
    target: Text;
    duration: number; // seconds to hold/repeat
    reps?: Text;
    difficulty: "Easy" | "Moderate";
    category: "neck" | "shoulders" | "upper-back";
    steps: Text[];
    benefit: Text;
    illustration: React.ReactNode;
}

// ─── SVG Illustrations (stick-figure style) ───────────────────────────────────
const Illustrations: Record<string, React.ReactNode> = {
    neck_tilt: (
        <svg viewBox="0 0 120 120" fill="none" className="w-full h-full">
            <circle cx="60" cy="22" r="12" stroke="currentColor" strokeWidth="2.5" />
            {/* Tilted neck */}
            <line x1="60" y1="34" x2="55" y2="50" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" />
            {/* Shoulders */}
            <line x1="30" y1="56" x2="90" y2="56" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" />
            {/* Spine */}
            <line x1="60" y1="56" x2="60" y2="90" stroke="var(--subtle)" strokeWidth="2" strokeLinecap="round" strokeDasharray="4 3" />
            {/* Tilt arrow */}
            <path d="M72 14 Q82 20 78 30" stroke="var(--good)" strokeWidth="2" fill="none" strokeLinecap="round" />
            <polyline points="78,30 74,28 80,26" fill="none" stroke="var(--good)" strokeWidth="1.5" strokeLinecap="round" />
        </svg>
    ),
    neck_rotation: (
        <svg viewBox="0 0 120 120" fill="none" className="w-full h-full">
            <circle cx="60" cy="22" r="12" stroke="currentColor" strokeWidth="2.5" />
            <line x1="60" y1="34" x2="60" y2="52" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" />
            <line x1="30" y1="56" x2="90" y2="56" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" />
            <line x1="60" y1="56" x2="60" y2="90" stroke="var(--subtle)" strokeWidth="2" strokeLinecap="round" strokeDasharray="4 3" />
            {/* Rotation arrows */}
            <path d="M40 18 Q46 8 60 10" stroke="var(--good)" strokeWidth="2" fill="none" strokeLinecap="round" />
            <polyline points="40,18 44,14 42,21" fill="none" stroke="var(--good)" strokeWidth="1.5" strokeLinecap="round" />
            <path d="M80 18 Q74 8 60 10" stroke="var(--away)" strokeWidth="2" fill="none" strokeLinecap="round" />
            <polyline points="80,18 76,14 78,21" fill="none" stroke="var(--away)" strokeWidth="1.5" strokeLinecap="round" />
        </svg>
    ),
    chin_tuck: (
        <svg viewBox="0 0 120 120" fill="none" className="w-full h-full">
            <circle cx="68" cy="22" r="12" stroke="currentColor" strokeWidth="2.5" />
            {/* Tucked position */}
            <line x1="65" y1="34" x2="62" y2="52" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" />
            <line x1="30" y1="56" x2="90" y2="56" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" />
            <line x1="60" y1="56" x2="60" y2="90" stroke="var(--subtle)" strokeWidth="2" strokeLinecap="round" strokeDasharray="4 3" />
            {/* Arrow showing tuck direction */}
            <path d="M80 28 Q76 36 68 38" stroke="var(--good)" strokeWidth="2" fill="none" strokeLinecap="round" />
            <polyline points="68,38 72,36 70,42" fill="none" stroke="var(--good)" strokeWidth="1.5" strokeLinecap="round" />
        </svg>
    ),
    shoulder_roll: (
        <svg viewBox="0 0 120 120" fill="none" className="w-full h-full">
            <circle cx="60" cy="22" r="12" stroke="currentColor" strokeWidth="2.5" />
            <line x1="60" y1="34" x2="60" y2="52" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" />
            <line x1="30" y1="56" x2="90" y2="56" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" />
            <line x1="60" y1="56" x2="60" y2="90" stroke="var(--subtle)" strokeWidth="2" strokeLinecap="round" strokeDasharray="4 3" />
            {/* Circular arrows at shoulders */}
            <path d="M25 48 Q18 56 25 65 Q34 72 38 60" stroke="var(--warn)" strokeWidth="2" fill="none" strokeLinecap="round" />
            <polyline points="38,60 35,55 41,56" fill="none" stroke="var(--warn)" strokeWidth="1.5" strokeLinecap="round" />
            <path d="M95 48 Q102 56 95 65 Q86 72 82 60" stroke="var(--warn)" strokeWidth="2" fill="none" strokeLinecap="round" />
            <polyline points="82,60 85,55 79,56" fill="none" stroke="var(--warn)" strokeWidth="1.5" strokeLinecap="round" />
        </svg>
    ),
    cross_body_stretch: (
        <svg viewBox="0 0 120 120" fill="none" className="w-full h-full">
            <circle cx="60" cy="22" r="12" stroke="currentColor" strokeWidth="2.5" />
            <line x1="60" y1="34" x2="60" y2="52" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" />
            <line x1="30" y1="56" x2="90" y2="56" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" />
            {/* Cross-body arm */}
            <line x1="30" y1="56" x2="75" y2="68" stroke="var(--away)" strokeWidth="2.5" strokeLinecap="round" />
            {/* Other arm pushing */}
            <line x1="90" y1="56" x2="75" y2="68" stroke="var(--away)" strokeWidth="2" strokeLinecap="round" strokeDasharray="4 3" />
            <line x1="60" y1="56" x2="60" y2="90" stroke="var(--subtle)" strokeWidth="2" strokeLinecap="round" strokeDasharray="4 3" />
        </svg>
    ),
    doorway_stretch: (
        <svg viewBox="0 0 120 120" fill="none" className="w-full h-full">
            {/* Door frame */}
            <rect x="20" y="15" width="80" height="90" rx="2" stroke="var(--line-strong)" strokeWidth="2" />
            <line x1="20" y1="15" x2="20" y2="105" stroke="var(--line-strong)" strokeWidth="3" strokeLinecap="round" />
            <line x1="100" y1="15" x2="100" y2="105" stroke="var(--line-strong)" strokeWidth="3" strokeLinecap="round" />
            {/* Person */}
            <circle cx="60" cy="38" r="10" stroke="currentColor" strokeWidth="2.5" />
            <line x1="60" y1="48" x2="60" y2="68" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" />
            {/* Arms on door frame */}
            <line x1="60" y1="56" x2="22" y2="48" stroke="var(--good)" strokeWidth="2.5" strokeLinecap="round" />
            <line x1="60" y1="56" x2="98" y2="48" stroke="var(--good)" strokeWidth="2.5" strokeLinecap="round" />
            <circle cx="22" cy="48" r="3" fill="var(--good)" />
            <circle cx="98" cy="48" r="3" fill="var(--good)" />
        </svg>
    ),
    upper_back_stretch: (
        <svg viewBox="0 0 120 120" fill="none" className="w-full h-full">
            <circle cx="60" cy="22" r="12" stroke="currentColor" strokeWidth="2.5" />
            <line x1="60" y1="34" x2="60" y2="52" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" />
            {/* Arms outstretched forward, hands clasped */}
            <line x1="30" y1="56" x2="60" y2="68" stroke="var(--good)" strokeWidth="2.5" strokeLinecap="round" />
            <line x1="90" y1="56" x2="60" y2="68" stroke="var(--good)" strokeWidth="2.5" strokeLinecap="round" />
            <circle cx="60" cy="68" r="4" fill="var(--good)" opacity="0.5" />
            <line x1="60" y1="56" x2="60" y2="90" stroke="var(--subtle)" strokeWidth="2" strokeLinecap="round" strokeDasharray="4 3" />
            {/* Curved back */}
            <path d="M44 52 Q48 60 44 68" stroke="var(--good)" strokeWidth="1.5" fill="none" strokeLinecap="round" strokeDasharray="3 3" />
        </svg>
    ),
    thoracic_extension: (
        <svg viewBox="0 0 120 120" fill="none" className="w-full h-full">
            {/* Chair */}
            <rect x="30" y="70" width="60" height="8" rx="2" fill="var(--line-strong)" />
            <rect x="84" y="40" width="8" height="38" rx="2" fill="var(--line-strong)" />
            {/* Person leaning back */}
            <circle cx="55" cy="35" r="11" stroke="currentColor" strokeWidth="2.5" />
            <path d="M55 46 Q54 60 60 70" stroke="currentColor" strokeWidth="2.5" fill="none" strokeLinecap="round" />
            <line x1="28" y1="58" x2="82" y2="52" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
            {/* Extension arc */}
            <path d="M48 52 Q54 64 62 58" stroke="var(--warn)" strokeWidth="2" fill="none" strokeLinecap="round" />
        </svg>
    ),
    cat_cow: (
        <svg viewBox="0 0 120 120" fill="none" className="w-full h-full">
            {/* Seated cat-cow */}
            <circle cx="60" cy="25" r="10" stroke="currentColor" strokeWidth="2.5" />
            {/* Arched spine (cat) */}
            <path d="M60 35 Q55 52 60 68" stroke="currentColor" strokeWidth="2.5" fill="none" strokeLinecap="round" />
            <path d="M50 48 Q60 42 70 48" stroke="var(--crit)" strokeWidth="2" fill="none" strokeLinecap="round" />
            {/* Cow arch shown as ghost */}
            <path d="M60 35 Q65 52 60 68" stroke="var(--subtle)" strokeWidth="1.5" fill="none" strokeLinecap="round" strokeDasharray="4 3" />
            <path d="M50 52 Q60 60 70 52" stroke="var(--subtle)" strokeWidth="1.5" fill="none" strokeLinecap="round" strokeDasharray="4 3" />
            {/* Double arrow */}
            <path d="M78 44 Q84 52 78 60" stroke="var(--good)" strokeWidth="2" fill="none" strokeLinecap="round" />
            <polyline points="78,44 82,48 76,49" fill="none" stroke="var(--good)" strokeWidth="1.5" strokeLinecap="round" />
            <polyline points="78,60 82,56 76,55" fill="none" stroke="var(--good)" strokeWidth="1.5" strokeLinecap="round" />
        </svg>
    ),
};

const EXERCISES: Exercise[] = [
    {
        id: "neck_tilt", duration: 30, difficulty: "Easy", category: "neck",
        title: { en: "Neck Side Stretch", th: "ยืดคอด้านข้าง" },
        target: { en: "Lateral Neck & Upper Trap", th: "คอด้านข้างและบ่า" },
        reps: { en: "3 × 30s each side", th: "ข้างละ 3 ครั้ง ครั้งละ 30 วินาที" },
        benefit: { en: "Relieves lateral neck tension from forward head posture", th: "คลายความตึงของคอด้านข้างที่เกิดจากการยื่นคอ" },
        illustration: Illustrations.neck_tilt,
        steps: [
            { en: "Sit upright with shoulders relaxed", th: "นั่งหลังตรง ปล่อยไหล่สบายๆ" },
            { en: "Slowly tilt your right ear toward your right shoulder", th: "ค่อยๆ เอียงหูขวาลงหาไหล่ขวา" },
            { en: "Hold 30 seconds — do not lift the opposite shoulder", th: "ค้างไว้ 30 วินาที อย่ายกไหล่อีกข้างขึ้น" },
            { en: "Return to center, then repeat on the left side", th: "กลับสู่ท่าตรง แล้วทำซ้ำอีกข้าง" },
        ],
    },
    {
        id: "neck_rotation", duration: 20, difficulty: "Easy", category: "neck",
        title: { en: "Neck Rotation", th: "หมุนคอ" },
        target: { en: "Sternocleidomastoid & Cervical Muscles", th: "กล้ามเนื้อคอด้านข้างและกระดูกคอ" },
        reps: { en: "5 slow rotations each side", th: "หมุนช้าๆ ข้างละ 5 ครั้ง" },
        benefit: { en: "Improves cervical range of motion and reduces stiffness", th: "เพิ่มระยะการเคลื่อนไหวของคอ และลดอาการคอแข็ง" },
        illustration: Illustrations.neck_rotation,
        steps: [
            { en: "Keep your spine tall and chin slightly tucked", th: "ยืดหลังตรง เก็บคางเล็กน้อย" },
            { en: "Slowly rotate your head to look over your right shoulder", th: "ค่อยๆ หันศีรษะไปมองข้ามไหล่ขวา" },
            { en: "Hold 2–3 seconds at the end range", th: "ค้างไว้ 2–3 วินาทีเมื่อหันสุด" },
            { en: "Return to center, then rotate left", th: "กลับสู่ท่าตรง แล้วหันไปทางซ้าย" },
            { en: "Perform 5 slow rotations on each side", th: "ทำช้าๆ ข้างละ 5 ครั้ง" },
        ],
    },
    {
        id: "chin_tuck", duration: 10, difficulty: "Easy", category: "neck",
        title: { en: "Chin Tuck", th: "เก็บคาง" },
        target: { en: "Deep Cervical Flexors", th: "กล้ามเนื้อคอชั้นลึกด้านหน้า" },
        reps: { en: "10 repetitions × 10s hold", th: "10 ครั้ง ค้างครั้งละ 10 วินาที" },
        benefit: { en: "Directly corrects forward head posture — the most common desk syndrome", th: "แก้อาการคอยื่นโดยตรง ซึ่งเป็นปัญหาที่พบบ่อยที่สุดของคนทำงานหน้าจอ" },
        illustration: Illustrations.chin_tuck,
        steps: [
            { en: "Sit or stand with good posture", th: "นั่งหรือยืนตัวตรง" },
            { en: "Look straight ahead and gently draw chin straight back", th: "มองตรงไปข้างหน้า แล้วค่อยๆ ดึงคางถอยไปข้างหลังตรงๆ" },
            { en: "You should feel a stretch at the base of your skull", th: "จะรู้สึกตึงบริเวณฐานกะโหลก" },
            { en: "Hold 10 seconds — imagine making a double chin", th: "ค้างไว้ 10 วินาที นึกภาพว่ากำลังทำคางสองชั้น" },
            { en: "Release and repeat 10 times", th: "ผ่อนออก แล้วทำซ้ำ 10 ครั้ง" },
        ],
    },
    {
        id: "shoulder_roll", duration: 20, difficulty: "Easy", category: "shoulders",
        title: { en: "Shoulder Rolls", th: "หมุนไหล่" },
        target: { en: "Trapezius & Deltoid", th: "บ่าและหัวไหล่" },
        reps: { en: "10 forward × 10 backward", th: "หมุนไปหน้า 10 ครั้ง ไปหลัง 10 ครั้ง" },
        benefit: { en: "Releases upper trapezius tension and improves shoulder circulation", th: "คลายบ่าที่ตึง และช่วยให้เลือดไหลเวียนบริเวณไหล่ดีขึ้น" },
        illustration: Illustrations.shoulder_roll,
        steps: [
            { en: "Sit upright with arms at your sides", th: "นั่งหลังตรง ปล่อยแขนไว้ข้างลำตัว" },
            { en: "Slowly roll both shoulders forward in large circles — 10 times", th: "ค่อยๆ หมุนไหล่ทั้งสองข้างไปข้างหน้าเป็นวงกว้าง 10 ครั้ง" },
            { en: "Then roll backward — 10 times", th: "จากนั้นหมุนไปข้างหลัง 10 ครั้ง" },
            { en: "Breathe deeply throughout the movement", th: "หายใจลึกๆ ตลอดการเคลื่อนไหว" },
        ],
    },
    {
        id: "cross_body_stretch", duration: 30, difficulty: "Easy", category: "shoulders",
        title: { en: "Cross-Body Shoulder Stretch", th: "ยืดไหล่ข้ามลำตัว" },
        target: { en: "Posterior Deltoid & Rhomboid", th: "ไหล่ด้านหลังและกล้ามเนื้อระหว่างสะบัก" },
        reps: { en: "3 × 30s each arm", th: "ข้างละ 3 ครั้ง ครั้งละ 30 วินาที" },
        benefit: { en: "Targets the back of the shoulder often tight from mouse use", th: "ยืดไหล่ด้านหลังที่มักตึงจากการใช้เมาส์" },
        illustration: Illustrations.cross_body_stretch,
        steps: [
            { en: "Bring your right arm across your chest at shoulder height", th: "ยกแขนขวาพาดผ่านหน้าอกที่ระดับไหล่" },
            { en: "Use your left hand to gently press the elbow toward your chest", th: "ใช้มือซ้ายค่อยๆ ดันข้อศอกเข้าหาหน้าอก" },
            { en: "Hold 30 seconds — keep your shoulder down, not raised", th: "ค้างไว้ 30 วินาที กดไหล่ลง อย่ายกไหล่" },
            { en: "Switch sides and repeat", th: "สลับข้างแล้วทำซ้ำ" },
        ],
    },
    {
        id: "doorway_stretch", duration: 30, difficulty: "Moderate", category: "shoulders",
        title: { en: "Doorway Chest Opener", th: "ยืดอกที่กรอบประตู" },
        target: { en: "Pectoralis Major & Anterior Deltoid", th: "กล้ามอกและไหล่ด้านหน้า" },
        reps: { en: "3 × 30s", th: "3 ครั้ง ครั้งละ 30 วินาที" },
        benefit: { en: "Opens the chest after hours of hunching over a keyboard", th: "เปิดหน้าอกหลังจากห่อไหล่พิมพ์งานมาหลายชั่วโมง" },
        illustration: Illustrations.doorway_stretch,
        steps: [
            { en: "Stand in a doorway with elbows at 90° and forearms on the frame", th: "ยืนที่ประตู งอศอก 90° วางแขนท่อนล่างแนบกรอบประตู" },
            { en: "Step forward with one foot through the doorway", th: "ก้าวเท้าข้างหนึ่งผ่านประตูไปข้างหน้า" },
            { en: "Lean forward gently until you feel the chest stretch", th: "ค่อยๆ เอนตัวไปข้างหน้าจนรู้สึกตึงที่หน้าอก" },
            { en: "Hold 30 seconds — breathe out and deepen the stretch", th: "ค้างไว้ 30 วินาที หายใจออกแล้วยืดให้ลึกขึ้น" },
            { en: "Can be done at the corner of any wall", th: "ทำที่มุมผนังก็ได้" },
        ],
    },
    {
        id: "upper_back_stretch", duration: 30, difficulty: "Easy", category: "upper-back",
        title: { en: "Upper Back Stretch", th: "ยืดหลังส่วนบน" },
        target: { en: "Thoracic Spine & Rhomboids", th: "หลังส่วนบนและกล้ามเนื้อระหว่างสะบัก" },
        reps: { en: "3 × 30s", th: "3 ครั้ง ครั้งละ 30 วินาที" },
        benefit: { en: "Reverses thoracic flexion from prolonged desk work", th: "แก้หลังส่วนบนที่งอจากการนั่งทำงานนานๆ" },
        illustration: Illustrations.upper_back_stretch,
        steps: [
            { en: "Interlace your fingers in front of your chest", th: "ประสานนิ้วมือไว้ด้านหน้าอก" },
            { en: "Turn palms away from you and push arms forward", th: "หันฝ่ามือออก แล้วดันแขนไปข้างหน้า" },
            { en: "Drop your head slightly and round your upper back", th: "ก้มศีรษะเล็กน้อย และโค้งหลังส่วนบน" },
            { en: "Hold 30 seconds — feel the stretch between your shoulder blades", th: "ค้างไว้ 30 วินาที จะรู้สึกตึงระหว่างสะบัก" },
        ],
    },
    {
        id: "thoracic_extension", duration: 20, difficulty: "Moderate", category: "upper-back",
        title: { en: "Chair Thoracic Extension", th: "แอ่นหลังส่วนบนกับเก้าอี้" },
        target: { en: "Thoracic Extensors", th: "กล้ามเนื้อเหยียดหลังส่วนบน" },
        reps: { en: "5 slow extensions", th: "แอ่นช้าๆ 5 ครั้ง" },
        benefit: { en: "Counteracts thoracic kyphosis from hours of forward bending", th: "แก้หลังค่อมที่เกิดจากการก้มตัวไปข้างหน้าหลายชั่วโมง" },
        illustration: Illustrations.thoracic_extension,
        steps: [
            { en: "Sit near the edge of your chair, back straight", th: "นั่งค่อนไปทางขอบเก้าอี้ หลังตรง" },
            { en: "Clasp hands behind your head, elbows wide", th: "ประสานมือไว้หลังศีรษะ กางศอกออก" },
            { en: "Gently arch backward over the top edge of the chair back", th: "ค่อยๆ แอ่นหลังไปข้างหลังเหนือขอบพนักพิง" },
            { en: "Look up toward the ceiling — hold 5 seconds", th: "มองขึ้นเพดาน ค้างไว้ 5 วินาที" },
            { en: "Return to upright and repeat 5 times", th: "กลับสู่ท่าตรง แล้วทำซ้ำ 5 ครั้ง" },
        ],
    },
    {
        id: "cat_cow", duration: 30, difficulty: "Easy", category: "upper-back",
        title: { en: "Seated Cat-Cow", th: "ท่าแมว-วัวแบบนั่ง" },
        target: { en: "Full Spinal Mobility", th: "การเคลื่อนไหวของกระดูกสันหลังทั้งแนว" },
        reps: { en: "10 slow breath cycles", th: "หายใจช้าๆ 10 รอบ" },
        benefit: { en: "Mobilises all spinal segments and relieves compression from sitting", th: "ขยับกระดูกสันหลังทุกข้อ และลดแรงกดจากการนั่ง" },
        illustration: Illustrations.cat_cow,
        steps: [
            { en: "Sit at the edge of your chair, feet flat on the floor", th: "นั่งที่ขอบเก้าอี้ วางเท้าราบกับพื้น" },
            { en: "Place hands on knees", th: "วางมือบนเข่า" },
            { en: "Inhale: arch your back, lift chest, look up (Cow)", th: "หายใจเข้า: แอ่นหลัง ยกอก มองขึ้น (ท่าวัว)" },
            { en: "Exhale: round your back, drop chin to chest (Cat)", th: "หายใจออก: โค้งหลัง ก้มคางลงหาอก (ท่าแมว)" },
            { en: "Flow through 10 slow breath cycles", th: "ทำต่อเนื่องช้าๆ 10 รอบลมหายใจ" },
        ],
    },
];

const CATEGORY_LABEL: Record<Exercise["category"], Text> = {
    neck: { en: "Neck", th: "คอ" }, shoulders: { en: "Shoulders", th: "ไหล่" }, "upper-back": { en: "Upper back", th: "หลังส่วนบน" },
};
const DIFFICULTY_LABEL: Record<Exercise["difficulty"], Text> = {
    Easy: { en: "Easy", th: "ง่าย" }, Moderate: { en: "Moderate", th: "ปานกลาง" },
};
const CATEGORY_COLOR: Record<Exercise["category"], string> = {
    neck: TONE.info, shoulders: TONE.away, "upper-back": TONE.good,
};
const DIFFICULTY_COLOR = { Easy: TONE.good, Moderate: TONE.warn };

// ─── Timer Component ──────────────────────────────────────────────────────────
function ExerciseTimer({ duration, onComplete }: { duration: number; onComplete: () => void }) {
    const { t } = useI18n();
    const [remaining, setRemaining] = useState(duration);
    const [running, setRunning] = useState(false);
    const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);

    const start = () => {
        if (running) return;
        setRunning(true);
        intervalRef.current = setInterval(() => {
            setRemaining(r => {
                if (r <= 1) {
                    clearInterval(intervalRef.current!);
                    setRunning(false);
                    onComplete();
                    return 0;
                }
                return r - 1;
            });
        }, 1000);
    };

    const reset = () => {
        clearInterval(intervalRef.current!);
        setRunning(false);
        setRemaining(duration);
    };

    useEffect(() => () => { if (intervalRef.current) clearInterval(intervalRef.current); }, []);

    const pct = ((duration - remaining) / duration) * 100;
    const r = 28, circ = 2 * Math.PI * r;
    const stroke = circ - (pct / 100) * circ;

    return (
        <div className="flex items-center gap-4">
            <div className="relative h-16 w-16 shrink-0" role="timer" aria-live="off" aria-label={t(`${remaining} seconds remaining`, `เหลือ ${remaining} วินาที`)}>
                <svg viewBox="0 0 72 72" className="h-16 w-16 -rotate-90" aria-hidden="true">
                    <circle cx="36" cy="36" r={r} fill="none" stroke={TONE.grid} strokeWidth="5" />
                    <circle cx="36" cy="36" r={r} fill="none" stroke={remaining === 0 ? TONE.good : TONE.accent} strokeWidth="5"
                        strokeLinecap="round" strokeDasharray={circ} strokeDashoffset={stroke}
                        style={{ transition: "stroke-dashoffset 0.9s linear" }} />
                </svg>
                <span className="absolute inset-0 grid place-items-center font-mono text-sm font-semibold text-fg tabular-nums">{remaining}{t("s", " วิ")}</span>
            </div>
            <div className="flex gap-2">
                <Button size="sm" onClick={start} disabled={running || remaining === 0}>
                    {remaining === 0 ? <IconCheck className="h-3.5 w-3.5" /> : <IconPlay className="h-3.5 w-3.5" />}
                    {remaining === 0 ? t("Done", "เสร็จแล้ว") : running ? t("Running", "กำลังจับเวลา") : t("Start", "เริ่ม")}
                </Button>
                <Button size="sm" variant="secondary" onClick={reset} aria-label={t("Reset timer", "รีเซ็ตเวลา")}>
                    <IconRotate className="h-3.5 w-3.5" />{t("Reset", "รีเซ็ต")}
                </Button>
            </div>
        </div>
    );
}

// ─── Exercise Card ────────────────────────────────────────────────────────────
function ExerciseCard({ ex }: { ex: Exercise }) {
    const { t, pick } = useI18n();
    const [expanded, setExpanded] = useState(false);
    const [done, setDone] = useState(false);
    const color = CATEGORY_COLOR[ex.category];
    const panelId = `ex-${ex.id}-steps`;

    return (
        <Card className={cx("flex flex-col overflow-hidden transition-colors duration-150", done ? "border-good/40" : "hover:border-line-strong")}>
            <div className="flex gap-4 p-5">
                <div className="h-20 w-20 shrink-0 rounded-xl p-2 ring-1 ring-line" style={{ background: alpha(color, 7), color }} aria-hidden="true">
                    {ex.illustration}
                </div>
                <div className="min-w-0 flex-1">
                    <div className="flex items-start justify-between gap-2">
                        <h3 className="text-sm font-semibold leading-tight text-fg">{pick(ex.title)}</h3>
                        {done
                            ? <Badge color={TONE.good}><IconCheck className="h-3 w-3" />{t("Done", "เสร็จแล้ว")}</Badge>
                            : <Badge color={DIFFICULTY_COLOR[ex.difficulty]}>{pick(DIFFICULTY_LABEL[ex.difficulty])}</Badge>}
                    </div>
                    <p className="mt-1 text-xs font-medium" style={{ color }}>{pick(ex.target)}</p>
                    <p className="mt-1.5 text-xs leading-relaxed text-muted">{pick(ex.benefit)}</p>
                    <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-subtle">
                        <span className="flex items-center gap-1.5"><IconClock className="h-3.5 w-3.5" /><span className="font-mono tabular-nums">{ex.duration}{t("s", " วินาที")}</span></span>
                        {ex.reps && <span>{pick(ex.reps)}</span>}
                    </div>
                </div>
            </div>

            <button type="button" onClick={() => setExpanded(e => !e)} aria-expanded={expanded} aria-controls={panelId}
                className="mt-auto flex w-full cursor-pointer items-center justify-between border-t border-line px-5 py-3 text-left text-xs font-medium text-muted transition-colors hover:bg-surface-2/50 hover:text-fg">
                {expanded ? t("Hide instructions", "ซ่อนวิธีทำ") : t("Instructions & timer", "วิธีทำและตัวจับเวลา")}
                <IconChevronDown className={cx("h-4 w-4 transition-transform duration-200", expanded && "rotate-180")} />
            </button>

            {expanded && (
                <div id={panelId} className="space-y-4 border-t border-line bg-bg/30 px-5 pb-5 pt-4">
                    <ol className="space-y-2.5">
                        {ex.steps.map((s, i) => (
                            <li key={i} className="flex items-start gap-3">
                                <span className="mt-0.5 grid h-5 w-5 shrink-0 place-items-center rounded-full font-mono text-[11px] font-semibold"
                                    style={{ background: alpha(color, 12), color }}>{i + 1}</span>
                                <p className="text-sm leading-relaxed text-muted">{pick(s)}</p>
                            </li>
                        ))}
                    </ol>
                    <div className="flex flex-wrap items-center justify-between gap-4 border-t border-line pt-4">
                        <ExerciseTimer duration={ex.duration} onComplete={() => setDone(true)} />
                        <Button size="sm" variant={done ? "secondary" : "ghost"} onClick={() => setDone(d => !d)} aria-pressed={done}
                            className={done ? "text-good" : undefined}>
                            <IconCheck className="h-3.5 w-3.5" />
                            {done ? t("Completed", "ทำแล้ว") : t("Mark done", "ทำเครื่องหมายว่าทำแล้ว")}
                        </Button>
                    </div>
                </div>
            )}
        </Card>
    );
}

// ─── Main Page ────────────────────────────────────────────────────────────────
type Filter = "all" | Exercise["category"];

export default function ExercisesPage() {
    const { t, pick } = useI18n();
    const [currentState, setCurrentState] = useState<string | null>(null);
    const [filter, setFilter] = useState<Filter>("all");

    useEffect(() => {
        const poll = setInterval(() => {
            getJson<{ state: string }>("/status", isStatus)
                .then(d => { setCurrentState(d.state); })
                .catch(() => { setCurrentState(null); });
        }, 2000);
        return () => clearInterval(poll);
    }, []);

    const isCritical = currentState === "CRITICAL" || currentState === "BAD";
    const exercises = filter === "all" ? EXERCISES : EXERCISES.filter(e => e.category === filter);
    const count = (c: Exercise["category"]) => EXERCISES.filter(e => e.category === c).length;

    const options: { value: Filter; label: React.ReactNode }[] = [
        { value: "all", label: <>{t("All", "ทั้งหมด")} <span className="font-mono text-xs text-subtle">{EXERCISES.length}</span></> },
        ...(["neck", "shoulders", "upper-back"] as const).map(c => ({
            value: c as Filter,
            label: <>{pick(CATEGORY_LABEL[c])} <span className="font-mono text-xs text-subtle">{count(c)}</span></>,
        })),
    ];

    return (
        <>
            <PageHeader
                title={t("Exercises", "ท่ายืดเหยียด")}
                description={t("Guided stretches for the neck, shoulders and upper back, the areas office syndrome hits first.",
                    "ท่ายืดสำหรับคอ ไหล่ และหลังส่วนบน ซึ่งเป็นจุดที่ออฟฟิศซินโดรมมักเกิดก่อน")}
                actions={<Segmented label={t("Body area", "ส่วนของร่างกาย")} value={filter} onChange={setFilter} options={options} />}
            />

            {isCritical && (
                <Banner color={TONE.crit} icon={<IconAlert className="h-5 w-5" />}
                    title={currentState === "CRITICAL"
                        ? t("Poor posture for too long", "นั่งผิดท่านานเกินไป")
                        : t("Poor posture for a while", "นั่งผิดท่ามาสักพักแล้ว")}>
                    {t("Take a 2–3 minute break. A quick routine:", "พักสัก 2–3 นาที ลองท่าสั้นๆ เหล่านี้:")}{" "}
                    <span className="mt-2 flex flex-wrap gap-2">
                        {["chin_tuck", "neck_tilt", "shoulder_roll", "upper_back_stretch"].map(id => {
                            const ex = EXERCISES.find(e => e.id === id)!;
                            return (
                                <button key={id} type="button" onClick={() => setFilter(ex.category)}
                                    className="cursor-pointer rounded-full border border-line-strong bg-surface-2 px-3 py-1 text-xs font-medium text-fg transition-colors hover:border-accent/50">
                                    {pick(ex.title)}
                                </button>
                            );
                        })}
                    </span>
                </Banner>
            )}

            <div className="grid items-start gap-4 md:grid-cols-2 xl:grid-cols-3">
                {exercises.map(ex => <ExerciseCard key={ex.id} ex={ex} />)}
            </div>
        </>
    );
}
