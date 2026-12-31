import type { AppErrorBody, LogEntry, SessionState } from "../types";
import { onPictureDemand, picturesWanted, showFrames } from "./frames";

export type SocketStatus = "connecting" | "open" | "closed";

export type SocketHandlers = {
  onState: (state: SessionState) => void;
  onLogs: (entries: LogEntry[]) => void;
  onError: (err: AppErrorBody) => void;
  onStatus: (status: SocketStatus) => void;
};

let socket: WebSocket | null = null;

function send(msg: object): boolean {
  if (socket?.readyState !== WebSocket.OPEN) return false;
  socket.send(JSON.stringify(msg));
  return true;
}

/** For actions that come in quick succession, such as scrubbing. False if offline. */
export function sendAction(name: string, payload: Record<string, unknown> = {}) {
  return send({ type: "action", name, payload });
}

/** Stay connected to the app, reconnecting after a drop. Returns a stop function. */
export function connect(handlers: SocketHandlers) {
  let stopped = false;
  let attempt = 0;
  let timer: number | undefined;
  const url = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`;

  // Pictures only while a panel shows them and the tab is in front
  const askForPictures = () => send({ type: "frames", on: picturesWanted() && !document.hidden });
  onPictureDemand(askForPictures);
  document.addEventListener("visibilitychange", askForPictures);

  const open = () => {
    handlers.onStatus("connecting");
    const ws = new WebSocket(url);
    ws.binaryType = "arraybuffer";
    socket = ws;
    ws.onopen = () => {
      attempt = 0;
      handlers.onStatus("open");
      askForPictures();
    };
    ws.onclose = () => {
      if (stopped) return;
      handlers.onStatus("closed");
      attempt += 1;
      timer = window.setTimeout(open, Math.min(8000, 400 * 2 ** Math.min(attempt, 4)));
    };
    ws.onmessage = (ev) => {
      if (ev.data instanceof ArrayBuffer) {
        showFrames(ev.data);
        return;
      }
      const msg = JSON.parse(ev.data);
      if (msg.type === "state") handlers.onState(msg.state);
      else if (msg.type === "log") handlers.onLogs([msg]);
      else if (msg.type === "logs") handlers.onLogs(msg.logs);
      else if (msg.type === "error") handlers.onError(msg);
    };
  };
  open();

  return () => {
    stopped = true;
    window.clearTimeout(timer);
    document.removeEventListener("visibilitychange", askForPictures);
    onPictureDemand(() => undefined);
    socket?.close();
    socket = null;
  };
}
