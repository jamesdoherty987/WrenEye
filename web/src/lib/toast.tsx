import { createContext, useCallback, useContext, useState, type ReactNode } from "react";
import { ApiError } from "../api/client";
import type { Toast } from "../types";

export type ShowToast = (t: Omit<Toast, "id">) => void;

const Ctx = createContext<{ toasts: Toast[]; show: ShowToast; dismiss: (id: string) => void; clearErrors: () => void }>({
  toasts: [],
  show: () => undefined,
  dismiss: () => undefined,
  clearErrors: () => undefined,
});

export function ToastProvider({ children }: { children: ReactNode }) {
  const [toasts, setToasts] = useState<Toast[]>([]);
  const dismiss = useCallback((id: string) => setToasts((all) => all.filter((t) => t.id !== id)), []);
  const clearErrors = useCallback(() => setToasts((all) => all.filter((t) => t.kind !== "error")), []);
  const show = useCallback<ShowToast>(
    (toast) => {
      const id = crypto.randomUUID?.() ?? String(Math.random());
      // The same message again replaces the first instead of piling up
      setToasts((all) => [
        ...all.filter((t) => t.title !== toast.title || t.detail !== toast.detail).slice(-2),
        { ...toast, id },
      ]);
      window.setTimeout(() => dismiss(id), toast.kind === "error" ? 10_000 : 4500);
    },
    [dismiss],
  );
  return <Ctx.Provider value={{ toasts, show, dismiss, clearErrors }}>{children}</Ctx.Provider>;
}

export const useToasts = () => useContext(Ctx);

export function errorToast(e: unknown): Omit<Toast, "id"> {
  if (e instanceof ApiError) {
    return { kind: "error", title: e.body.title, detail: e.body.detail, hint: e.body.hint };
  }
  return {
    kind: "error",
    title: "Can’t reach Scorejury",
    detail: "Check that the app is still running on this computer.",
  };
}

/** Runs one job at a time and reports failures. `run` resolves to true on success. */
export function useRun() {
  const { show, clearErrors } = useToasts();
  const [busy, setBusy] = useState(false);
  const run = useCallback(
    async (job: () => Promise<unknown>, done?: string): Promise<boolean> => {
      setBusy(true);
      try {
        await job();
        clearErrors(); // an old failure no longer matters once something works
        if (done) show({ kind: "success", title: done });
        return true;
      } catch (e) {
        show(errorToast(e));
        return false;
      } finally {
        setBusy(false);
      }
    },
    [show, clearErrors],
  );
  return { busy, run };
}
