import { Component, useCallback, useEffect, useState, type ReactNode } from "react";
import { Keyboard, ScrollText, Watch } from "lucide-react";
import { clearLogs } from "./api/client";
import { ActivityLog } from "./components/ActivityLog";
import { LogoMark } from "./components/Logo";
import { Shortcuts } from "./components/Shortcuts";
import { Toasts } from "./components/Toasts";
import { Button, Empty, cx } from "./components/ui";
import { useKeys } from "./lib/keys";
import { connect, type SocketStatus } from "./lib/socket";
import { errorToast, useToasts } from "./lib/toast";
import { ClipsPage } from "./pages/Clips";
import { SettingsPage } from "./pages/Settings";
import { SetupPage } from "./pages/Setup";
import { TestsPage } from "./pages/Tests";
import { TrainPage } from "./pages/Train";
import { WatchPage } from "./pages/Watch";
import type { LogEntry, SessionState, TabId } from "./types";

const TABS: { id: TabId; label: string }[] = [
  { id: "watch", label: "Watch" },
  { id: "setup", label: "Setup" },
  { id: "clips", label: "Clips" },
  { id: "tests", label: "Tests" },
  { id: "train", label: "Train" },
  { id: "settings", label: "Settings" },
];

const SETUP_DONE = "scorejury_setup_done";
const LOG_KEPT = 200;

// "#tests/some_shot" is a place inside Tests
const tabInAddress = () => TABS.find((t) => t.id === location.hash.slice(1).split("/")[0])?.id;

/** The open tab lives in the address, so refresh and Back work. */
function useTab() {
  const [tab, setTab] = useState<TabId>(
    () => tabInAddress() ?? (localStorage.getItem(SETUP_DONE) ? "watch" : "setup"),
  );
  useEffect(() => {
    const read = () => setTab(tabInAddress() ?? "watch");
    window.addEventListener("hashchange", read);
    return () => window.removeEventListener("hashchange", read);
  }, []);
  useEffect(() => {
    document.title = `${TABS.find((t) => t.id === tab)?.label} · Scorejury`;
  }, [tab]);
  const go = useCallback((next: TabId) => {
    location.hash = next;
  }, []);
  return [tab, go] as const;
}

export default function App() {
  const [tab, go] = useTab();
  const [state, setState] = useState<SessionState | null>(null);
  const [status, setStatus] = useState<SocketStatus>("connecting");
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [open, setOpen] = useState<"log" | "keys" | null>(null);
  const { show } = useToasts();

  useEffect(
    () =>
      connect({
        onState: setState,
        onStatus: setStatus,
        onLogs: (entries) =>
          setLogs((all) => {
            const seen = new Set(all.map((l) => l.id));
            return [...all, ...entries.filter((l) => !seen.has(l.id))].slice(-LOG_KEPT);
          }),
        onError: (err) => show({ kind: "error", title: err.title, detail: err.detail, hint: err.hint }),
      }),
    [show],
  );

  // A mouse click shouldn't leave a button holding the focus, or the next
  // Space would press it again instead of playing the clip
  useEffect(() => {
    const release = (e: MouseEvent) => {
      const el = document.activeElement;
      if (e.detail > 0 && el instanceof HTMLButtonElement) el.blur();
    };
    window.addEventListener("click", release);
    return () => window.removeEventListener("click", release);
  }, []);

  useKeys({ "?": () => setOpen("keys") });

  return (
    <div className="flex h-full flex-col">
      <header className="z-30 flex shrink-0 flex-wrap items-center border-b border-ink-600 bg-ink-900 pl-5 pr-3">
        <a href="#watch" aria-label="Scorejury" className="mr-8 flex h-14 items-center gap-2.5">
          <LogoMark />
          <span className="display text-[15px] tracking-[-0.01em]">Scorejury</span>
        </a>
        <nav aria-label="Pages" className="flex max-md:order-last max-md:-ml-3 max-md:w-full max-md:overflow-x-auto">
          {TABS.map((t) => (
            <a
              key={t.id}
              href={`#${t.id}`}
              aria-current={tab === t.id ? "page" : undefined}
              className={cx(
                "relative flex h-11 items-center px-3.5 font-semibold transition-colors -outline-offset-2 md:h-14",
                "after:absolute after:inset-x-3.5 after:bottom-0 after:h-[3px]",
                tab === t.id ? "text-paper after:bg-pitch" : "text-paper/60 hover:text-paper",
              )}
            >
              {t.label}
            </a>
          ))}
        </nav>
        <div className="ml-auto flex items-center gap-1">
          <Status state={state} connected={status === "open"} />
          <Button look="ghost" icon aria-label="Activity" title="Activity" onClick={() => setOpen("log")}>
            <ScrollText size={18} />
          </Button>
          <Button look="ghost" icon aria-label="Keyboard shortcuts" title="Keyboard shortcuts (?)" onClick={() => setOpen("keys")}>
            <Keyboard size={18} />
          </Button>
        </div>
      </header>

      {status === "closed" || (status === "connecting" && state) ? (
        <div role="alert" className="shrink-0 bg-wide px-5 py-2 text-center font-semibold text-ink-900">
          Lost the connection to Scorejury. Check that it’s still running on this computer. Trying again…
        </div>
      ) : null}

      <main className="min-h-0 flex-1 overflow-y-auto">
        <Crash key={tab}>
          {tab === "watch" ? <WatchPage state={state} go={go} /> : null}
          {tab === "setup" ? (
            <SetupPage
              state={state}
              onFinished={() => {
                localStorage.setItem(SETUP_DONE, "1");
                go("watch");
              }}
            />
          ) : null}
          {tab === "clips" ? <ClipsPage go={go} /> : null}
          {tab === "tests" ? <TestsPage /> : null}
          {tab === "train" ? <TrainPage /> : null}
          {tab === "settings" ? <SettingsPage state={state} /> : null}
        </Crash>
      </main>

      <Toasts />
      {open === "keys" ? <Shortcuts onClose={() => setOpen(null)} /> : null}
      {open === "log" ? (
        <ActivityLog
          logs={logs}
          onClose={() => setOpen(null)}
          onClear={() => {
            setLogs([]);
            void clearLogs().catch((e) => show(errorToast(e)));
          }}
        />
      ) : null}
    </div>
  );
}

function Status({ state, connected }: { state: SessionState | null; connected: boolean }) {
  const [text, dot] = !connected
    ? ["Not connected", "bg-wide"]
    : !state || state.switching
      ? ["Opening", "bg-paper/50"]
      : state.phase === "replay"
        ? ["Replay", "bg-post"]
        : state.phase === "deciding"
          ? ["Checking", "animate-pulse bg-wide"]
          : state.phase === "align"
            ? ["Marking posts", "bg-pitch"]
            : !state.source_ready
              ? ["Nothing open", "bg-ink-500"]
              : state.camera_errors.some(Boolean)
                ? ["Camera problem", "bg-bad"]
                : state.mode === "demo"
                  ? ["Demo", "bg-pitch"]
                  : [state.detect_armed ? "Watching" : "Cameras on", "bg-pitch"];
  const fps = connected && state?.mode === "local" && state.source_ready && state.fps > 0;
  return (
    <div role="status" className="mr-2 hidden items-center gap-2 text-[13px] text-paper/70 sm:flex">
      <span className={cx("size-2", dot)} aria-hidden />
      {text}
      {fps ? <span className="nums text-paper/50">{Math.round(state.fps)} fps</span> : null}
      {connected && state?.referee.on ? (
        <a
          href="#settings"
          title={state.referee.devices ? "Calls are showing on the referee’s watch" : "The referee’s watch is on, but nothing is connected"}
          className={cx("ml-2 flex items-center gap-1 hover:text-paper", !state.referee.devices && "text-wide")}
        >
          <Watch size={16} aria-hidden />
          <span className="nums">
            {state.referee.devices}
            <span className="sr-only"> connected to the referee’s watch</span>
          </span>
        </a>
      ) : null}
    </div>
  );
}

/** A page that breaks shows this instead of a blank window. */
class Crash extends Component<{ children: ReactNode }, { error: Error | null }> {
  state = { error: null as Error | null };
  static getDerivedStateFromError(error: Error) {
    return { error };
  }
  render() {
    if (!this.state.error) return this.props.children;
    return (
      <Empty title="This page stopped working">
        <p>Your clips and labels are safe on disk.</p>
        <p className="mt-2 text-[13px] text-paper/50">{this.state.error.message}</p>
        <Button className="mt-5" look="primary" onClick={() => location.reload()}>
          Reload
        </Button>
      </Empty>
    );
  }
}
