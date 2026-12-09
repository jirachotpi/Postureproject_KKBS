"use client";
import { useState, useEffect, useRef } from "react";

import { API_BASE } from "../lib/api";
import { Badge, Banner, Button, Card, PageHeader, Segmented, TONE, alpha, cx } from "../components/ui";
import { IconAlert, IconCheck, IconChevronDown, IconClock, IconPlay, IconRotate } from "../components/icons";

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

const CATEGORY_LABEL: Record<Exercise["category"], string> = {
    neck: "Neck", shoulders: "Shoulders", "upper-back": "Upper back",
};
const CATEGORY_COLOR: Record<Exercise["category"], string> = {
    neck: TONE.info, shoulders: TONE.away, "upper-back": TONE.good,
};
const DIFFICULTY_COLOR = { Easy: TONE.good, Moderate: TONE.warn };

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
        <div className="flex items-center gap-4">
            <div className="relative h-16 w-16 shrink-0" role="timer" aria-live="off" aria-label={`${remaining} seconds remaining`}>
                <svg viewBox="0 0 72 72" className="h-16 w-16 -rotate-90" aria-hidden="true">
                    <circle cx="36" cy="36" r={r} fill="none" stroke={TONE.grid} strokeWidth="5" />
                    <circle cx="36" cy="36" r={r} fill="none" stroke={remaining === 0 ? TONE.good : TONE.accent} strokeWidth="5"
                        strokeLinecap="round" strokeDasharray={circ} strokeDashoffset={stroke}
                        style={{ transition: "stroke-dashoffset 0.9s linear" }} />
                </svg>
                <span className="absolute inset-0 grid place-items-center font-mono text-sm font-semibold text-fg tabular-nums">{remaining}s</span>
            </div>
            <div className="flex gap-2">
                <Button size="sm" onClick={start} disabled={running || remaining === 0}>
                    {remaining === 0 ? <IconCheck className="h-3.5 w-3.5" /> : <IconPlay className="h-3.5 w-3.5" />}
                    {remaining === 0 ? "Done" : running ? "Running" : "Start"}
                </Button>
                <Button size="sm" variant="secondary" onClick={reset} aria-label="Reset timer">
                    <IconRotate className="h-3.5 w-3.5" />Reset
                </Button>
            </div>
        </div>
    );
}

// ─── Exercise Card ────────────────────────────────────────────────────────────
function ExerciseCard({ ex }: { ex: Exercise }) {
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
                        <h3 className="text-sm font-semibold leading-tight text-fg">{ex.title}</h3>
                        {done
                            ? <Badge color={TONE.good}><IconCheck className="h-3 w-3" />Done</Badge>
                            : <Badge color={DIFFICULTY_COLOR[ex.difficulty]}>{ex.difficulty}</Badge>}
                    </div>
                    <p className="mt-1 text-xs font-medium" style={{ color }}>{ex.target}</p>
                    <p className="mt-1.5 text-xs leading-relaxed text-muted">{ex.benefit}</p>
                    <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-subtle">
                        <span className="flex items-center gap-1.5"><IconClock className="h-3.5 w-3.5" /><span className="font-mono tabular-nums">{ex.duration}s</span></span>
                        {ex.reps && <span>{ex.reps}</span>}
                    </div>
                </div>
            </div>

            <button type="button" onClick={() => setExpanded(e => !e)} aria-expanded={expanded} aria-controls={panelId}
                className="mt-auto flex w-full cursor-pointer items-center justify-between border-t border-line px-5 py-3 text-left text-xs font-medium text-muted transition-colors hover:bg-surface-2/50 hover:text-fg">
                {expanded ? "Hide instructions" : "Instructions & timer"}
                <IconChevronDown className={cx("h-4 w-4 transition-transform duration-200", expanded && "rotate-180")} />
            </button>

            {expanded && (
                <div id={panelId} className="space-y-4 border-t border-line bg-bg/30 px-5 pb-5 pt-4">
                    <ol className="space-y-2.5">
                        {ex.steps.map((s, i) => (
                            <li key={i} className="flex items-start gap-3">
                                <span className="mt-0.5 grid h-5 w-5 shrink-0 place-items-center rounded-full font-mono text-[11px] font-semibold"
                                    style={{ background: alpha(color, 12), color }}>{i + 1}</span>
                                <p className="text-sm leading-relaxed text-muted">{s.text}</p>
                            </li>
                        ))}
                    </ol>
                    <div className="flex flex-wrap items-center justify-between gap-4 border-t border-line pt-4">
                        <ExerciseTimer duration={ex.duration} onComplete={() => setDone(true)} />
                        <Button size="sm" variant={done ? "secondary" : "ghost"} onClick={() => setDone(d => !d)} aria-pressed={done}
                            className={done ? "text-good" : undefined}>
                            <IconCheck className="h-3.5 w-3.5" />
                            {done ? "Completed" : "Mark done"}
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
    const [currentState, setCurrentState] = useState<string | null>(null);
    const [filter, setFilter] = useState<Filter>("all");

    useEffect(() => {
        const poll = setInterval(() => {
            fetch(`${API_BASE}/status`, { cache: "no-store" })
                .then(r => r.json())
                .then(d => { setCurrentState(d.state); })
                .catch(() => { setCurrentState(null); });
        }, 2000);
        return () => clearInterval(poll);
    }, []);

    const isCritical = currentState === "CRITICAL" || currentState === "BAD";
    const exercises = filter === "all" ? EXERCISES : EXERCISES.filter(e => e.category === filter);
    const count = (c: Exercise["category"]) => EXERCISES.filter(e => e.category === c).length;

    const options: { value: Filter; label: React.ReactNode }[] = [
        { value: "all", label: <>All <span className="font-mono text-xs text-subtle">{EXERCISES.length}</span></> },
        ...(["neck", "shoulders", "upper-back"] as const).map(c => ({
            value: c as Filter,
            label: <>{CATEGORY_LABEL[c]} <span className="font-mono text-xs text-subtle">{count(c)}</span></>,
        })),
    ];

    return (
        <>
            <PageHeader
                title="Exercises"
                description="Guided stretches for the neck, shoulders and upper back — the areas office syndrome hits first."
                actions={<Segmented label="Body area" value={filter} onChange={setFilter} options={options} />}
            />

            {isCritical && (
                <Banner color={TONE.crit} icon={<IconAlert className="h-5 w-5" />}
                    title={`Prolonged ${currentState?.toLowerCase()} posture detected`}>
                    Take a 2–3 minute break. A quick routine:{" "}
                    <span className="mt-2 flex flex-wrap gap-2">
                        {["chin_tuck", "neck_tilt", "shoulder_roll", "upper_back_stretch"].map(id => {
                            const ex = EXERCISES.find(e => e.id === id)!;
                            return (
                                <button key={id} type="button" onClick={() => setFilter(ex.category)}
                                    className="cursor-pointer rounded-full border border-line-strong bg-surface-2 px-3 py-1 text-xs font-medium text-fg transition-colors hover:border-accent/50">
                                    {ex.title}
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
