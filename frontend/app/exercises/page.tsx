"use client";
import { useState, useEffect, useRef } from "react";

const API_BASE = "http://localhost:8000";

// ─── Exercise Data ────────────────────────────────────────────────────────────
interface Step { text: string }
interface Exercise {
    id: string;
    title: string;
    target: string;
    duration: number; // seconds to hold/repeat
    reps?: string;
    difficulty: "Easy" | "Moderate";
    category: "neck" | "shoulders" | "upper-back";
    steps: Step[];
    benefit: string;
    illustration: React.ReactNode;
}

// ─── SVG Illustrations (stick-figure style) ───────────────────────────────────
const Illustrations: Record<string, React.ReactNode> = {
    neck_tilt: (
        <svg viewBox="0 0 120 120" fill="none" className="w-full h-full">
            <circle cx="60" cy="22" r="12" stroke="#4F7CFF" strokeWidth="2.5" />
            {/* Tilted neck */}
            <line x1="60" y1="34" x2="55" y2="50" stroke="#4F7CFF" strokeWidth="2.5" strokeLinecap="round" />
            {/* Shoulders */}
            <line x1="30" y1="56" x2="90" y2="56" stroke="#4F7CFF" strokeWidth="2.5" strokeLinecap="round" />
            {/* Spine */}
            <line x1="60" y1="56" x2="60" y2="90" stroke="#94A3B8" strokeWidth="2" strokeLinecap="round" strokeDasharray="4 3" />
            {/* Tilt arrow */}
            <path d="M72 14 Q82 20 78 30" stroke="#22C55E" strokeWidth="2" fill="none" strokeLinecap="round" />
            <polyline points="78,30 74,28 80,26" fill="none" stroke="#22C55E" strokeWidth="1.5" strokeLinecap="round" />
        </svg>
    ),
    neck_rotation: (
        <svg viewBox="0 0 120 120" fill="none" className="w-full h-full">
            <circle cx="60" cy="22" r="12" stroke="#4F7CFF" strokeWidth="2.5" />
            <line x1="60" y1="34" x2="60" y2="52" stroke="#4F7CFF" strokeWidth="2.5" strokeLinecap="round" />
            <line x1="30" y1="56" x2="90" y2="56" stroke="#4F7CFF" strokeWidth="2.5" strokeLinecap="round" />
            <line x1="60" y1="56" x2="60" y2="90" stroke="#94A3B8" strokeWidth="2" strokeLinecap="round" strokeDasharray="4 3" />
            {/* Rotation arrows */}
            <path d="M40 18 Q46 8 60 10" stroke="#22C55E" strokeWidth="2" fill="none" strokeLinecap="round" />
            <polyline points="40,18 44,14 42,21" fill="none" stroke="#22C55E" strokeWidth="1.5" strokeLinecap="round" />
            <path d="M80 18 Q74 8 60 10" stroke="#A855F7" strokeWidth="2" fill="none" strokeLinecap="round" />
            <polyline points="80,18 76,14 78,21" fill="none" stroke="#A855F7" strokeWidth="1.5" strokeLinecap="round" />
        </svg>
    ),
    chin_tuck: (
        <svg viewBox="0 0 120 120" fill="none" className="w-full h-full">
            <circle cx="68" cy="22" r="12" stroke="#4F7CFF" strokeWidth="2.5" />
            {/* Tucked position */}
            <line x1="65" y1="34" x2="62" y2="52" stroke="#4F7CFF" strokeWidth="2.5" strokeLinecap="round" />
            <line x1="30" y1="56" x2="90" y2="56" stroke="#4F7CFF" strokeWidth="2.5" strokeLinecap="round" />
            <line x1="60" y1="56" x2="60" y2="90" stroke="#94A3B8" strokeWidth="2" strokeLinecap="round" strokeDasharray="4 3" />
            {/* Arrow showing tuck direction */}
            <path d="M80 28 Q76 36 68 38" stroke="#22C55E" strokeWidth="2" fill="none" strokeLinecap="round" />
            <polyline points="68,38 72,36 70,42" fill="none" stroke="#22C55E" strokeWidth="1.5" strokeLinecap="round" />
        </svg>
    ),
    shoulder_roll: (
        <svg viewBox="0 0 120 120" fill="none" className="w-full h-full">
            <circle cx="60" cy="22" r="12" stroke="#4F7CFF" strokeWidth="2.5" />
            <line x1="60" y1="34" x2="60" y2="52" stroke="#4F7CFF" strokeWidth="2.5" strokeLinecap="round" />
            <line x1="30" y1="56" x2="90" y2="56" stroke="#4F7CFF" strokeWidth="2.5" strokeLinecap="round" />
            <line x1="60" y1="56" x2="60" y2="90" stroke="#94A3B8" strokeWidth="2" strokeLinecap="round" strokeDasharray="4 3" />
            {/* Circular arrows at shoulders */}
            <path d="M25 48 Q18 56 25 65 Q34 72 38 60" stroke="#F59E0B" strokeWidth="2" fill="none" strokeLinecap="round" />
            <polyline points="38,60 35,55 41,56" fill="none" stroke="#F59E0B" strokeWidth="1.5" strokeLinecap="round" />
            <path d="M95 48 Q102 56 95 65 Q86 72 82 60" stroke="#F59E0B" strokeWidth="2" fill="none" strokeLinecap="round" />
            <polyline points="82,60 85,55 79,56" fill="none" stroke="#F59E0B" strokeWidth="1.5" strokeLinecap="round" />
        </svg>
    ),
    cross_body_stretch: (
        <svg viewBox="0 0 120 120" fill="none" className="w-full h-full">
            <circle cx="60" cy="22" r="12" stroke="#4F7CFF" strokeWidth="2.5" />
            <line x1="60" y1="34" x2="60" y2="52" stroke="#4F7CFF" strokeWidth="2.5" strokeLinecap="round" />
            <line x1="30" y1="56" x2="90" y2="56" stroke="#4F7CFF" strokeWidth="2.5" strokeLinecap="round" />
            {/* Cross-body arm */}
            <line x1="30" y1="56" x2="75" y2="68" stroke="#A855F7" strokeWidth="2.5" strokeLinecap="round" />
            {/* Other arm pushing */}
            <line x1="90" y1="56" x2="75" y2="68" stroke="#A855F7" strokeWidth="2" strokeLinecap="round" strokeDasharray="4 3" />
            <line x1="60" y1="56" x2="60" y2="90" stroke="#94A3B8" strokeWidth="2" strokeLinecap="round" strokeDasharray="4 3" />
        </svg>
    ),
    doorway_stretch: (
        <svg viewBox="0 0 120 120" fill="none" className="w-full h-full">
            {/* Door frame */}
            <rect x="20" y="15" width="80" height="90" rx="2" stroke="#E2E8F0" strokeWidth="2" />
            <line x1="20" y1="15" x2="20" y2="105" stroke="#CBD5E1" strokeWidth="3" strokeLinecap="round" />
            <line x1="100" y1="15" x2="100" y2="105" stroke="#CBD5E1" strokeWidth="3" strokeLinecap="round" />
            {/* Person */}
            <circle cx="60" cy="38" r="10" stroke="#4F7CFF" strokeWidth="2.5" />
            <line x1="60" y1="48" x2="60" y2="68" stroke="#4F7CFF" strokeWidth="2.5" strokeLinecap="round" />
            {/* Arms on door frame */}
            <line x1="60" y1="56" x2="22" y2="48" stroke="#10B981" strokeWidth="2.5" strokeLinecap="round" />
            <line x1="60" y1="56" x2="98" y2="48" stroke="#10B981" strokeWidth="2.5" strokeLinecap="round" />
            <circle cx="22" cy="48" r="3" fill="#10B981" />
            <circle cx="98" cy="48" r="3" fill="#10B981" />
        </svg>
    ),
    upper_back_stretch: (
        <svg viewBox="0 0 120 120" fill="none" className="w-full h-full">
            <circle cx="60" cy="22" r="12" stroke="#4F7CFF" strokeWidth="2.5" />
            <line x1="60" y1="34" x2="60" y2="52" stroke="#4F7CFF" strokeWidth="2.5" strokeLinecap="round" />
            {/* Arms outstretched forward, hands clasped */}
            <line x1="30" y1="56" x2="60" y2="68" stroke="#10B981" strokeWidth="2.5" strokeLinecap="round" />
            <line x1="90" y1="56" x2="60" y2="68" stroke="#10B981" strokeWidth="2.5" strokeLinecap="round" />
            <circle cx="60" cy="68" r="4" fill="#10B981" opacity="0.5" />
            <line x1="60" y1="56" x2="60" y2="90" stroke="#94A3B8" strokeWidth="2" strokeLinecap="round" strokeDasharray="4 3" />
            {/* Curved back */}
            <path d="M44 52 Q48 60 44 68" stroke="#10B981" strokeWidth="1.5" fill="none" strokeLinecap="round" strokeDasharray="3 3" />
        </svg>
    ),
    thoracic_extension: (
        <svg viewBox="0 0 120 120" fill="none" className="w-full h-full">
            {/* Chair */}
            <rect x="30" y="70" width="60" height="8" rx="2" fill="#E2E8F0" />
            <rect x="84" y="40" width="8" height="38" rx="2" fill="#E2E8F0" />
            {/* Person leaning back */}
            <circle cx="55" cy="35" r="11" stroke="#4F7CFF" strokeWidth="2.5" />
            <path d="M55 46 Q54 60 60 70" stroke="#4F7CFF" strokeWidth="2.5" fill="none" strokeLinecap="round" />
            <line x1="28" y1="58" x2="82" y2="52" stroke="#4F7CFF" strokeWidth="2" strokeLinecap="round" />
            {/* Extension arc */}
            <path d="M48 52 Q54 64 62 58" stroke="#F59E0B" strokeWidth="2" fill="none" strokeLinecap="round" />
        </svg>
    ),
    cat_cow: (
        <svg viewBox="0 0 120 120" fill="none" className="w-full h-full">
            {/* Seated cat-cow */}
            <circle cx="60" cy="25" r="10" stroke="#4F7CFF" strokeWidth="2.5" />
            {/* Arched spine (cat) */}
            <path d="M60 35 Q55 52 60 68" stroke="#4F7CFF" strokeWidth="2.5" fill="none" strokeLinecap="round" />
            <path d="M50 48 Q60 42 70 48" stroke="#F43F5E" strokeWidth="2" fill="none" strokeLinecap="round" />
            {/* Cow arch shown as ghost */}
            <path d="M60 35 Q65 52 60 68" stroke="#94A3B8" strokeWidth="1.5" fill="none" strokeLinecap="round" strokeDasharray="4 3" />
            <path d="M50 52 Q60 60 70 52" stroke="#94A3B8" strokeWidth="1.5" fill="none" strokeLinecap="round" strokeDasharray="4 3" />
            {/* Double arrow */}
            <path d="M78 44 Q84 52 78 60" stroke="#22C55E" strokeWidth="2" fill="none" strokeLinecap="round" />
            <polyline points="78,44 82,48 76,49" fill="none" stroke="#22C55E" strokeWidth="1.5" strokeLinecap="round" />
            <polyline points="78,60 82,56 76,55" fill="none" stroke="#22C55E" strokeWidth="1.5" strokeLinecap="round" />
        </svg>
    ),
};

const EXERCISES: Exercise[] = [
    {
        id: "neck_tilt", title: "Neck Side Stretch", target: "Lateral Neck & Upper Trap", duration: 30,
        reps: "3 × 30s each side", difficulty: "Easy", category: "neck",
        benefit: "Relieves lateral neck tension from forward head posture",
        illustration: Illustrations.neck_tilt,
        steps: [
            { text: "Sit upright with shoulders relaxed" },
            { text: "Slowly tilt your right ear toward your right shoulder" },
            { text: "Hold 30 seconds — do not lift the opposite shoulder" },
            { text: "Return to center, then repeat on the left side" },
        ],
    },
    {
        id: "neck_rotation", title: "Neck Rotation", target: "Sternocleidomastoid & Cervical Muscles", duration: 20,
        reps: "5 slow rotations each side", difficulty: "Easy", category: "neck",
        benefit: "Improves cervical range of motion and reduces stiffness",
        illustration: Illustrations.neck_rotation,
        steps: [
            { text: "Keep your spine tall and chin slightly tucked" },
            { text: "Slowly rotate your head to look over your right shoulder" },
            { text: "Hold 2–3 seconds at the end range" },
            { text: "Return to center, then rotate left" },
            { text: "Perform 5 slow rotations on each side" },
        ],
    },
    {
        id: "chin_tuck", title: "Chin Tuck", target: "Deep Cervical Flexors", duration: 10,
        reps: "10 repetitions × 10s hold", difficulty: "Easy", category: "neck",
        benefit: "Directly corrects forward head posture — the most common desk syndrome",
        illustration: Illustrations.chin_tuck,
        steps: [
            { text: "Sit or stand with good posture" },
            { text: "Look straight ahead and gently draw chin straight back" },
            { text: "You should feel a stretch at the base of your skull" },
            { text: "Hold 10 seconds — imagine making a double chin" },
            { text: "Release and repeat 10 times" },
        ],
    },
    {
        id: "shoulder_roll", title: "Shoulder Rolls", target: "Trapezius & Deltoid", duration: 20,
        reps: "10 forward × 10 backward", difficulty: "Easy", category: "shoulders",
        benefit: "Releases upper trapezius tension and improves shoulder circulation",
        illustration: Illustrations.shoulder_roll,
        steps: [
            { text: "Sit upright with arms at your sides" },
            { text: "Slowly roll both shoulders forward in large circles — 10 times" },
            { text: "Then roll backward — 10 times" },
            { text: "Breathe deeply throughout the movement" },
        ],
    },
    {
        id: "cross_body_stretch", title: "Cross-Body Shoulder Stretch", target: "Posterior Deltoid & Rhomboid", duration: 30,
        reps: "3 × 30s each arm", difficulty: "Easy", category: "shoulders",
        benefit: "Targets the back of the shoulder often tight from mouse use",
        illustration: Illustrations.cross_body_stretch,
        steps: [
            { text: "Bring your right arm across your chest at shoulder height" },
            { text: "Use your left hand to gently press the elbow toward your chest" },
            { text: "Hold 30 seconds — keep your shoulder down, not raised" },
            { text: "Switch sides and repeat" },
        ],
    },
    {
        id: "doorway_stretch", title: "Doorway Chest Opener", target: "Pectoralis Major & Anterior Deltoid", duration: 30,
        reps: "3 × 30s", difficulty: "Moderate", category: "shoulders",
        benefit: "Opens the chest after hours of hunching over a keyboard",
        illustration: Illustrations.doorway_stretch,
        steps: [
            { text: "Stand in a doorway with elbows at 90° and forearms on the frame" },
            { text: "Step forward with one foot through the doorway" },
            { text: "Lean forward gently until you feel the chest stretch" },
            { text: "Hold 30 seconds — breathe out and deepen the stretch" },
            { text: "Can be done at the corner of any wall" },
        ],
    },
    {
        id: "upper_back_stretch", title: "Upper Back Stretch", target: "Thoracic Spine & Rhomboids", duration: 30,
        reps: "3 × 30s", difficulty: "Easy", category: "upper-back",
        benefit: "Reverses thoracic flexion from prolonged desk work",
        illustration: Illustrations.upper_back_stretch,
        steps: [
            { text: "Interlace your fingers in front of your chest" },
            { text: "Turn palms away from you and push arms forward" },
            { text: "Drop your head slightly and round your upper back" },
            { text: "Hold 30 seconds — feel the stretch between your shoulder blades" },
        ],
    },
    {
        id: "thoracic_extension", title: "Chair Thoracic Extension", target: "Thoracic Extensors", duration: 20,
        reps: "5 slow extensions", difficulty: "Moderate", category: "upper-back",
        benefit: "Counteracts thoracic kyphosis from hours of forward bending",
        illustration: Illustrations.thoracic_extension,
        steps: [
            { text: "Sit near the edge of your chair, back straight" },
            { text: "Clasp hands behind your head, elbows wide" },
            { text: "Gently arch backward over the top edge of the chair back" },
            { text: "Look up toward the ceiling — hold 5 seconds" },
            { text: "Return to upright and repeat 5 times" },
        ],
    },
    {
        id: "cat_cow", title: "Seated Cat-Cow", target: "Full Spinal Mobility", duration: 30,
        reps: "10 slow breath cycles", difficulty: "Easy", category: "upper-back",
        benefit: "Mobilises all spinal segments and relieves compression from sitting",
        illustration: Illustrations.cat_cow,
        steps: [
            { text: "Sit at the edge of your chair, feet flat on the floor" },
            { text: "Place hands on knees" },
            { text: "Inhale: arch your back, lift chest, look up (Cow)" },
            { text: "Exhale: round your back, drop chin to chest (Cat)" },
            { text: "Flow through 10 slow breath cycles" },
        ],
    },
];

const CATEGORIES = [
    { key: "all", label: "All Exercises" },
    { key: "neck", label: "Neck" },
    { key: "shoulders", label: "Shoulders" },
    { key: "upper-back", label: "Upper Back" },
] as const;

// ─── Timer Component ──────────────────────────────────────────────────────────
function ExerciseTimer({ duration, onComplete }: { duration: number; onComplete: () => void }) {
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
        <div className="flex flex-col items-center gap-3">
            {/* Ring */}
            <div className="relative w-20 h-20">
                <svg viewBox="0 0 72 72" className="w-20 h-20 -rotate-90">
                    <circle cx="36" cy="36" r={r} fill="none" stroke="#F1F5F9" strokeWidth="5" />
                    <circle cx="36" cy="36" r={r} fill="none" stroke="url(#tgrad)" strokeWidth="5"
                        strokeLinecap="round" strokeDasharray={circ} strokeDashoffset={stroke} style={{ transition: "stroke-dashoffset 0.9s linear" }} />
                    <defs>
                        <linearGradient id="tgrad" x1="0" y1="0" x2="1" y2="0">
                            <stop offset="0%" stopColor="#4F7CFF" />
                            <stop offset="100%" stopColor="#10B981" />
                        </linearGradient>
                    </defs>
                </svg>
                <div className="absolute inset-0 flex items-center justify-center">
                    <span className="text-lg font-extrabold text-slate-800 tabular-nums">{remaining}s</span>
                </div>
            </div>
            {/* Controls */}
            <div className="flex gap-2">
                <button onClick={start} disabled={running || remaining === 0}
                    className="px-4 py-1.5 rounded-xl text-xs font-bold text-white disabled:opacity-40 transition"
                    style={{ background: "linear-gradient(135deg,#4F7CFF,#10B981)" }}>
                    {remaining === 0 ? "Done" : "Start"}
                </button>
                <button onClick={reset}
                    className="px-4 py-1.5 rounded-xl text-xs font-bold border border-slate-200 text-slate-500 hover:bg-slate-50 transition">
                    Reset
                </button>
            </div>
        </div>
    );
}

// ─── Exercise Card ────────────────────────────────────────────────────────────
const CATEGORY_STYLE: Record<string, { accent: string; bg: string }> = {
    neck: { accent: "#4F7CFF", bg: "#EEF2FF" },
    shoulders: { accent: "#A855F7", bg: "#F5F3FF" },
    "upper-back": { accent: "#10B981", bg: "#F0FDF4" },
};
const DIFFICULTY_STYLE = {
    Easy: { color: "#22C55E", bg: "#F0FDF4", border: "#BBF7D0" },
    Moderate: { color: "#F59E0B", bg: "#FFFBEB", border: "#FDE68A" },
};

function ExerciseCard({ ex }: { ex: Exercise }) {
    const [expanded, setExpanded] = useState(false);
    const [done, setDone] = useState(false);
    const cs = CATEGORY_STYLE[ex.category];
    const ds = DIFFICULTY_STYLE[ex.difficulty];

    return (
        <div className={`bg-white rounded-3xl border shadow-sm overflow-hidden transition-all hover:shadow-md ${done ? "border-emerald-200" : "border-slate-100"}`}>
            {/* Header */}
            <div className="p-5 flex gap-4">
                {/* Illustration */}
                <div className="w-20 h-20 rounded-2xl flex-shrink-0 p-2" style={{ background: cs.bg }}>
                    {ex.illustration}
                </div>
                {/* Info */}
                <div className="flex-1 min-w-0">
                    <div className="flex items-start justify-between gap-2 mb-1">
                        <h3 className="font-extrabold text-slate-900 text-sm leading-tight">{ex.title}</h3>
                        <span className="text-xs font-bold px-2 py-0.5 rounded-full border flex-shrink-0"
                            style={{ color: ds.color, background: ds.bg, borderColor: ds.border }}>
                            {ex.difficulty}
                        </span>
                    </div>
                    <p className="text-xs font-semibold mb-1.5" style={{ color: cs.accent }}>{ex.target}</p>
                    <p className="text-xs text-slate-400 leading-relaxed">{ex.benefit}</p>
                    <div className="flex items-center gap-3 mt-2.5">
                        <span className="text-xs font-semibold text-slate-500 bg-slate-50 px-2.5 py-1 rounded-lg border border-slate-100">{ex.duration}s</span>
                        {ex.reps && <span className="text-xs text-slate-400">{ex.reps}</span>}
                    </div>
                </div>
            </div>

            {/* Expand toggle */}
            <button onClick={() => setExpanded(e => !e)}
                className="w-full px-5 py-2.5 border-t border-slate-50 text-left flex items-center justify-between text-xs font-bold text-slate-400 hover:bg-slate-50/50 transition">
                {expanded ? "Hide instructions" : "View instructions & timer"}
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round"
                    className={`w-4 h-4 transition-transform ${expanded ? "rotate-180" : ""}`}>
                    <polyline points="6 9 12 15 18 9" />
                </svg>
            </button>

            {/* Expanded content */}
            {expanded && (
                <div className="px-5 pb-5 pt-3 border-t border-slate-50 space-y-4">
                    {/* Steps */}
                    <div className="space-y-2">
                        {ex.steps.map((s, i) => (
                            <div key={i} className="flex gap-3 items-start">
                                <div className="w-5 h-5 rounded-full flex items-center justify-center flex-shrink-0 mt-0.5 text-xs font-extrabold"
                                    style={{ background: cs.bg, color: cs.accent }}>
                                    {i + 1}
                                </div>
                                <p className="text-sm text-slate-600 font-medium leading-relaxed">{s.text}</p>
                            </div>
                        ))}
                    </div>

                    {/* Timer + done */}
                    <div className="flex items-center justify-between gap-4 pt-3 border-t border-slate-50">
                        <ExerciseTimer duration={ex.duration} onComplete={() => setDone(true)} />
                        <button onClick={() => setDone(d => !d)}
                            className={`flex items-center gap-1.5 px-4 py-2 rounded-xl text-xs font-bold transition ${done ? "text-emerald-600 bg-emerald-50 border border-emerald-200" : "text-slate-500 bg-slate-50 border border-slate-200 hover:bg-slate-100"}`}>
                            {done && (
                                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2.5} strokeLinecap="round" strokeLinejoin="round" className="w-3.5 h-3.5">
                                    <polyline points="20 6 9 17 4 12" />
                                </svg>
                            )}
                            {done ? "Completed" : "Mark done"}
                        </button>
                    </div>
                </div>
            )}
        </div>
    );
}

// ─── Main Page ────────────────────────────────────────────────────────────────
export default function ExercisesPage() {
    const [currentState, setCurrentState] = useState<string | null>(null);
    const [filter, setFilter] = useState<"all" | "neck" | "shoulders" | "upper-back">("all");
    const [backendOnline, setBackendOnline] = useState(false);

    useEffect(() => {
        const poll = setInterval(() => {
            fetch(`${API_BASE}/status`, { cache: "no-store" })
                .then(r => r.json())
                .then(d => { setCurrentState(d.state); setBackendOnline(true); })
                .catch(() => { setBackendOnline(false); setCurrentState(null); });
        }, 2000);
        return () => clearInterval(poll);
    }, []);

    const isCritical = currentState === "CRITICAL" || currentState === "BAD";
    const exercises = filter === "all" ? EXERCISES : EXERCISES.filter(e => e.category === filter);

    return (
        <main className="min-h-screen p-4 sm:p-6 md:p-8"
            style={{ background: "linear-gradient(145deg,#F0F4FF 0%,#FAF5FF 50%,#F0FDF4 100%)", fontFamily: "var(--font-jakarta,'Plus Jakarta Sans',sans-serif)" }}>

            {/* ── Header ── */}
            <div className="mb-6">
                <h1 className="text-3xl sm:text-4xl font-extrabold text-slate-900 tracking-tight leading-none">
                    Exercise{" "}
                    <span style={{ background: "linear-gradient(135deg,#10B981,#4F7CFF)", WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent" }}>
                        Suggestions
                    </span>
                </h1>
                <p className="text-slate-400 mt-2 text-sm font-medium">Guided stretches for neck, shoulders, and upper back — targeting office syndrome patterns</p>
            </div>

            {/* ── CRITICAL Banner ── */}
            {isCritical && (
                <div className="mb-6 p-4 rounded-2xl border border-red-200 bg-red-50 flex items-center gap-4">
                    <div className="w-10 h-10 rounded-xl bg-red-100 text-red-500 flex items-center justify-center flex-shrink-0">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round" className="w-5 h-5">
                            <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
                            <line x1="12" y1="9" x2="12" y2="13" /><line x1="12" y1="17" x2="12.01" y2="17" />
                        </svg>
                    </div>
                    <div className="flex-1">
                        <p className="text-sm font-extrabold text-red-700">Prolonged {currentState} posture detected</p>
                        <p className="text-xs text-red-500 mt-0.5">Time to take a 2–3 minute stretch break. Pick any routine below.</p>
                    </div>
                    <div className="w-2 h-2 rounded-full bg-red-400 animate-pulse flex-shrink-0" style={{ boxShadow: "0 0 0 4px #FECDD3" }} />
                </div>
            )}

            {/* ── Recommended routine when critical ── */}
            {isCritical && (
                <div className="mb-6 p-5 rounded-2xl border border-indigo-100 bg-white shadow-sm">
                    <p className="text-xs font-bold text-slate-400 uppercase tracking-widest mb-3">Recommended Quick Routine (5 min)</p>
                    <div className="flex gap-2 flex-wrap">
                        {["chin_tuck", "neck_tilt", "shoulder_roll", "upper_back_stretch"].map(id => {
                            const ex = EXERCISES.find(e => e.id === id)!;
                            const cs = CATEGORY_STYLE[ex.category];
                            return (
                                <button key={id} onClick={() => setFilter(ex.category as typeof filter)}
                                    className="flex items-center gap-2 px-3 py-2 rounded-xl border text-xs font-bold transition hover:shadow-sm"
                                    style={{ background: cs.bg, color: cs.accent, borderColor: cs.bg }}>
                                    {ex.title}
                                </button>
                            );
                        })}
                    </div>
                </div>
            )}

            {/* ── Quick Stats ── */}
            <div className="grid grid-cols-3 gap-4 mb-6">
                {[
                    { label: "Neck", count: EXERCISES.filter(e => e.category === "neck").length, accent: "#4F7CFF", bg: "#EEF2FF" },
                    { label: "Shoulders", count: EXERCISES.filter(e => e.category === "shoulders").length, accent: "#A855F7", bg: "#F5F3FF" },
                    { label: "Upper Back", count: EXERCISES.filter(e => e.category === "upper-back").length, accent: "#10B981", bg: "#F0FDF4" },
                ].map(s => (
                    <div key={s.label} className="bg-white rounded-2xl border border-slate-100 shadow-sm p-4 text-center">
                        <div className="text-2xl font-extrabold" style={{ color: s.accent }}>{s.count}</div>
                        <div className="text-xs font-semibold text-slate-400 mt-0.5">{s.label}</div>
                    </div>
                ))}
            </div>

            {/* ── Filters ── */}
            <div className="flex gap-2 mb-5 flex-wrap">
                {CATEGORIES.map(c => (
                    <button key={c.key} onClick={() => setFilter(c.key)}
                        className="px-4 py-2 rounded-xl text-xs font-bold transition-all border"
                        style={filter === c.key
                            ? { background: "linear-gradient(135deg,#10B981,#4F7CFF)", color: "white", borderColor: "transparent" }
                            : { background: "white", color: "#64748B", borderColor: "#E2E8F0" }}>
                        {c.label}
                    </button>
                ))}
            </div>

            {/* ── Exercise Grid ── */}
            <div className="grid grid-cols-1 lg:grid-cols-2 xl:grid-cols-3 gap-5">
                {exercises.map(ex => <ExerciseCard key={ex.id} ex={ex} />)}
            </div>

            <p className="text-center text-xs text-slate-300 mt-10 font-medium">
                {backendOnline ? `Backend online · Current posture: ${currentState}` : "Backend offline — showing all exercises"}
            </p>
        </main>
    );
}
