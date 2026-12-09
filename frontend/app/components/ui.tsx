// Shared building blocks so every page uses the same cards, badges and controls.
import type { ButtonHTMLAttributes, ReactNode } from "react";

/** Theme-aware colours (CSS variables from globals.css) for inline SVG and computed styles. */
export const TONE = {
    good: "var(--good)",
    warn: "var(--warn)",
    bad: "var(--bad)",
    crit: "var(--crit)",
    away: "var(--away)",
    info: "var(--info)",
    accent: "var(--accent)",
    idle: "var(--subtle)",
    // chart chrome
    grid: "var(--line)",
    surface: "var(--surface)",
    fg: "var(--fg)",
} as const;

/** `color` at `pct`% opacity. Works for CSS variables, unlike appending a hex alpha. */
export function alpha(color: string, pct: number) {
    return `color-mix(in srgb, ${color} ${pct}%, transparent)`;
}

export function cx(...classes: (string | false | null | undefined)[]) {
    return classes.filter(Boolean).join(" ");
}

// ─── Layout ───────────────────────────────────────────────────────────────────
export function PageHeader({ title, description, actions }: {
    title: string; description?: ReactNode; actions?: ReactNode;
}) {
    return (
        <header className="mb-6 flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
            <div className="min-w-0">
                <h1 className="text-2xl font-semibold tracking-tight text-fg sm:text-[28px]">{title}</h1>
                {description && <p className="mt-1.5 max-w-2xl text-sm leading-relaxed text-muted">{description}</p>}
            </div>
            {actions && <div className="flex shrink-0 flex-wrap items-center gap-2">{actions}</div>}
        </header>
    );
}

export function Card({ children, className }: { children: ReactNode; className?: string }) {
    return <section className={cx("rounded-2xl border border-line bg-surface", className)}>{children}</section>;
}

export function CardHeader({ title, description, icon, action, className }: {
    title: string; description?: ReactNode; icon?: ReactNode; action?: ReactNode; className?: string;
}) {
    return (
        <div className={cx("flex items-start justify-between gap-4", className)}>
            <div className="flex min-w-0 items-start gap-3">
                {icon && <span className="mt-0.5 shrink-0 text-subtle">{icon}</span>}
                <div className="min-w-0">
                    <h2 className="text-[15px] font-semibold text-fg">{title}</h2>
                    {description && <p className="mt-0.5 text-xs leading-relaxed text-subtle">{description}</p>}
                </div>
            </div>
            {action && <div className="shrink-0">{action}</div>}
        </div>
    );
}

// ─── Controls ─────────────────────────────────────────────────────────────────
type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & {
    variant?: "primary" | "secondary" | "ghost";
    size?: "sm" | "md";
};

export function Button({ variant = "primary", size = "md", className, type = "button", children, ...props }: ButtonProps) {
    return (
        <button
            type={type}
            className={cx(
                "inline-flex cursor-pointer items-center justify-center gap-2 rounded-lg font-medium whitespace-nowrap transition-colors duration-150 disabled:cursor-not-allowed disabled:opacity-50",
                size === "sm" ? "h-8 px-3 text-xs" : "h-10 px-4 text-sm",
                variant === "primary" && "bg-fg text-bg hover:bg-fg/85",
                variant === "secondary" && "border border-line-strong bg-surface text-fg hover:bg-surface-2",
                variant === "ghost" && "text-muted hover:bg-surface-2 hover:text-fg",
                className,
            )}
            {...props}
        >
            {children}
        </button>
    );
}

/** A row of mutually exclusive filter buttons. */
export function Segmented<T extends string>({ options, value, onChange, label, className }: {
    options: readonly { value: T; label: ReactNode }[];
    value: T;
    onChange: (v: T) => void;
    label: string;
    className?: string;
}) {
    return (
        <div role="group" aria-label={label} className={cx("inline-flex flex-wrap gap-1 rounded-xl border border-line bg-surface p-1", className)}>
            {options.map((o) => {
                const active = o.value === value;
                return (
                    <button
                        key={o.value}
                        type="button"
                        aria-pressed={active}
                        onClick={() => onChange(o.value)}
                        className={cx(
                            "inline-flex h-8 cursor-pointer items-center gap-1.5 rounded-lg px-3 text-sm font-medium transition-colors duration-150",
                            active ? "bg-surface-2 text-fg ring-1 ring-line-strong" : "text-muted hover:text-fg",
                        )}
                    >
                        {o.label}
                    </button>
                );
            })}
        </div>
    );
}

export function Spinner({ className = "h-4 w-4" }: { className?: string }) {
    return <span className={cx("inline-block animate-spin rounded-full border-2 border-current border-t-transparent", className)} aria-hidden="true" />;
}

// ─── Display ──────────────────────────────────────────────────────────────────
export function Badge({ color = TONE.idle, children, dot, pulse, solid, className }: {
    color?: string; children: ReactNode; dot?: boolean; pulse?: boolean; solid?: boolean; className?: string;
}) {
    return (
        <span
            className={cx("inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border px-2.5 py-0.5 text-xs font-medium", solid && "backdrop-blur", className)}
            style={{ color, borderColor: alpha(color, 30), background: solid ? alpha(TONE.surface, 88) : alpha(color, 8) }}
        >
            {dot && <span className={cx("h-1.5 w-1.5 rounded-full", pulse && "animate-pulse")} style={{ background: color }} aria-hidden="true" />}
            {children}
        </span>
    );
}

export function StatTile({ label, value, unit, hint, icon, color }: {
    label: string; value: ReactNode; unit?: string; hint?: ReactNode; icon?: ReactNode; color?: string;
}) {
    return (
        <Card className="p-4">
            <div className="flex items-center justify-between gap-2">
                <p className="truncate text-xs font-medium text-muted">{label}</p>
                {icon && <span className="shrink-0" style={{ color: color ?? TONE.idle }}>{icon}</span>}
            </div>
            <p className="mt-2 font-mono text-2xl font-semibold tracking-tight text-fg tabular-nums">
                {value}
                {unit && <span className="ml-0.5 text-sm font-normal text-subtle">{unit}</span>}
            </p>
            {hint && <p className="mt-1 truncate text-xs text-subtle">{hint}</p>}
        </Card>
    );
}

export function ProgressBar({ value, color = TONE.accent, label, className }: {
    value: number; color?: string; label: string; className?: string;
}) {
    const pct = Math.max(0, Math.min(100, value));
    return (
        <div role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(pct)}
            className={cx("h-1.5 overflow-hidden rounded-full bg-line", className)}>
            <div className="h-full rounded-full transition-[width] duration-500 ease-out" style={{ width: `${pct}%`, background: color }} />
        </div>
    );
}

export function Banner({ color, icon, title, children, action }: {
    color: string; icon?: ReactNode; title: ReactNode; children?: ReactNode; action?: ReactNode;
}) {
    return (
        <div className="mb-6 flex flex-col gap-3 rounded-xl border px-4 py-3.5 sm:flex-row sm:items-center"
            style={{ borderColor: alpha(color, 30), background: alpha(color, 6) }} role="status">
            <div className="flex min-w-0 flex-1 items-start gap-3">
                {icon && <span className="mt-0.5 shrink-0" style={{ color }}>{icon}</span>}
                <div className="min-w-0">
                    <p className="text-sm font-medium text-fg">{title}</p>
                    {children && <div className="mt-0.5 text-xs leading-relaxed text-muted">{children}</div>}
                </div>
            </div>
            {action && <div className="shrink-0">{action}</div>}
        </div>
    );
}

export function EmptyState({ icon, title, body }: { icon: ReactNode; title: string; body?: string }) {
    return (
        <div className="flex flex-col items-center justify-center gap-2 px-6 py-12 text-center">
            <span className="mb-1 grid h-11 w-11 place-items-center rounded-xl bg-surface-2 text-subtle ring-1 ring-line">{icon}</span>
            <p className="text-sm font-medium text-muted">{title}</p>
            {body && <p className="max-w-sm text-xs text-subtle">{body}</p>}
        </div>
    );
}
