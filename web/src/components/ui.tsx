import {
  useEffect,
  useRef,
  type ButtonHTMLAttributes,
  type CSSProperties,
  type ReactNode,
} from "react";
import { X } from "lucide-react";
import { callInfo } from "../callLabels";

export const cx = (...parts: (string | false | null | undefined)[]) => parts.filter(Boolean).join(" ");

// Spelled out in full: Tailwind drops class names it can't find in the source
const LOOK = {
  primary: "btn-primary",
  secondary: "btn-secondary",
  ghost: "btn-ghost",
  stop: "btn-stop",
};
const SIZE = { sm: "btn-sm", md: "", lg: "btn-lg" };

type ButtonProps = Omit<ButtonHTMLAttributes<HTMLButtonElement>, "disabled"> & {
  look?: keyof typeof LOOK;
  size?: keyof typeof SIZE;
  /** Square, for a single icon. Needs aria-label. */
  icon?: boolean;
  /** `true`, or the reason it can't be pressed, shown on hover and to screen readers. */
  off?: boolean | string;
};

export function Button({
  look = "secondary",
  size = "md",
  icon,
  off,
  className,
  title,
  onClick,
  ...rest
}: ButtonProps) {
  return (
    <button
      type="button"
      {...rest}
      // Not `disabled`: that would hide the reason from the mouse and the keyboard
      aria-disabled={off ? true : undefined}
      title={typeof off === "string" && off ? off : title}
      onClick={off ? (e) => e.preventDefault() : onClick}
      className={cx(
        "btn",
        LOOK[look],
        SIZE[size],
        icon && "btn-icon",
        className,
      )}
    />
  );
}

export function Segmented<T extends string | number | null>({
  label,
  options,
  value,
  onChange,
  off,
  className,
  size = "md",
}: {
  label: string;
  options: readonly { id: T; title: ReactNode; hint?: string }[];
  value: T;
  onChange: (value: T) => void;
  off?: boolean | string;
  className?: string;
  size?: "sm" | "md";
}) {
  return (
    <div role="group" aria-label={label} className={cx("flex border border-ink-600 bg-ink-850 p-0.5", className)}>
      {options.map((o) => (
        <button
          key={String(o.id)}
          type="button"
          aria-pressed={value === o.id}
          aria-disabled={off ? true : undefined}
          title={typeof off === "string" ? off : o.hint}
          onClick={() => !off && value !== o.id && onChange(o.id)}
          className={cx(
            "flex-1 whitespace-nowrap px-3 font-semibold transition-colors aria-disabled:cursor-not-allowed",
            size === "sm" ? "h-7 text-[13px]" : "h-9 text-sm",
            value === o.id
              ? "bg-paper text-ink-900"
              : "text-paper/65 hover:text-paper aria-disabled:hover:text-paper/65",
          )}
        >
          {o.title}
        </button>
      ))}
    </div>
  );
}

/** A coloured square and the call's name. */
export function CallTag({ call, className }: { call: string | null | undefined; className?: string }) {
  const info = callInfo(call);
  return (
    <span className={cx("inline-flex items-center gap-1.5 whitespace-nowrap font-semibold", info.text, className)}>
      <span className={cx("size-2 shrink-0", info.bg)} aria-hidden />
      {info.title}
    </span>
  );
}

/** The little on-air labels in the corner of a picture. */
export function Bug({ children, tone = "dark" }: { children: ReactNode; tone?: "dark" | "paper" }) {
  return (
    <span
      className={cx(
        "inline-flex h-6 items-center gap-1.5 px-2 text-[11px] font-bold uppercase tracking-[0.08em]",
        tone === "paper" ? "bg-paper text-ink-900" : "bg-ink-950/85 text-paper",
      )}
      style={{ fontStretch: "115%" }}
    >
      {children}
    </span>
  );
}

export function Notice({
  tone = "info",
  children,
  className,
}: {
  tone?: "info" | "warn" | "bad" | "good";
  children: ReactNode;
  className?: string;
}) {
  const line = { info: "border-l-post", warn: "border-l-wide", bad: "border-l-bad", good: "border-l-pitch" };
  return (
    <div className={cx("border border-l-[3px] border-ink-600 bg-ink-850 px-3 py-2.5 text-[13px] leading-relaxed text-paper/80", line[tone], className)}>
      {children}
    </div>
  );
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="flex h-full flex-col items-center justify-center gap-2 px-8 py-12 text-center">
      <div className="text-base font-semibold">{title}</div>
      {children ? <div className="max-w-sm text-pretty text-paper/60">{children}</div> : null}
    </div>
  );
}

export function Progress({ value, className, label }: { value: number; className?: string; label: string }) {
  const pct = Math.round(100 * Math.min(1, Math.max(0, value)));
  return (
    <div
      role="progressbar"
      aria-label={label}
      aria-valuenow={pct}
      aria-valuemin={0}
      aria-valuemax={100}
      className={cx("h-1 overflow-hidden bg-ink-600", className)}
    >
      <div
        className="h-full origin-left bg-pitch transition-transform duration-300"
        style={{ transform: `scaleX(${pct / 100})` } as CSSProperties}
      />
    </div>
  );
}

/** A modal on the browser's own <dialog>, which traps focus and closes on Esc. */
export function Dialog({
  title,
  onClose,
  children,
  footer,
  className = "max-w-lg",
}: {
  title: string;
  onClose: () => void;
  children: ReactNode;
  footer?: ReactNode;
  className?: string;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const body = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = ref.current;
    el?.showModal();
    // Rather than the close button, which the browser picks
    body.current?.focus();
    return () => el?.close();
  }, []);
  return (
    <dialog
      ref={ref}
      aria-label={title}
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      className={cx(
        "rise m-auto w-[calc(100%-2rem)] border border-ink-500 bg-ink-850 p-0 text-paper shadow-2xl shadow-black",
        className,
      )}
    >
      <div className="flex max-h-[85vh] flex-col">
        <div className="flex shrink-0 items-center justify-between border-b border-ink-600 py-3 pl-5 pr-3">
          <h2 className="display text-lg">{title}</h2>
          <Button look="ghost" size="sm" icon aria-label="Close" onClick={onClose}>
            <X size={18} />
          </Button>
        </div>
        <div ref={body} tabIndex={-1} className="min-h-0 flex-1 overflow-y-auto p-5 outline-none">
          {children}
        </div>
        {footer ? (
          <div className="flex shrink-0 justify-end gap-2 border-t border-ink-600 px-5 py-3">{footer}</div>
        ) : null}
      </div>
    </dialog>
  );
}
