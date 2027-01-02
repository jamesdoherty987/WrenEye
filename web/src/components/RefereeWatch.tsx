import { useCallback, useEffect, useState } from "react";
import { getReferee, newRefereeCode, setReferee, testReferee, type RefereeInfo } from "../api/client";
import { useRun } from "../lib/toast";
import { Button, Notice, Segmented } from "./ui";

/** Turns calls on a watch or phone on and off, and shows how to connect one. */
export function RefereeWatch({ devices }: { devices: number }) {
  const { busy, run } = useRun();
  const [info, setInfo] = useState<RefereeInfo | null>(null);

  const refresh = useCallback(() => getReferee().then(setInfo, () => undefined), []);
  useEffect(() => {
    void refresh();
    // The address changes when the laptop joins another network
    const timer = window.setInterval(() => void refresh(), 5000);
    return () => window.clearInterval(timer);
  }, [refresh]);

  const change = (job: () => Promise<RefereeInfo>, done?: string) => run(async () => setInfo(await job()), done);
  const link = info?.links[0];

  return (
    <section>
      <h2 className="mb-1 text-lg font-bold">Referee’s watch</h2>
      <div className="border-y border-ink-600 py-4">
        <div className="flex items-center justify-between gap-6">
          <div className="min-w-0">
            <div className="font-semibold">Show calls on a watch or phone</div>
            <p className="mt-0.5 text-pretty text-[13px] text-paper/60">
              Each call appears there as soon as it’s made. Other devices on your network can then open the calls with a
              code, but not the cameras or clips.
            </p>
          </div>
          <Segmented
            label="Show calls on a watch or phone"
            className="w-28 shrink-0"
            off={busy || !info}
            options={[
              { id: "on", title: "On" },
              { id: "off", title: "Off" },
            ]}
            value={info?.on ? "on" : "off"}
            onChange={(v) => void change(() => setReferee(v === "on"))}
          />
        </div>

        {info?.on ? (
          <div className="mt-5 flex flex-wrap gap-6">
            {link ? (
              <img
                src={`/api/referee/qr?for=${encodeURIComponent(link)}`}
                alt="QR code that opens the calls"
                className="size-44 shrink-0 bg-white [image-rendering:pixelated]"
              />
            ) : null}
            <div className="flex min-w-[260px] flex-1 flex-col items-start gap-4">
              {link ? (
                <div>
                  <p className="text-pretty text-paper/80">
                    Join the same Wi-Fi as this computer, then scan the code or open this address:
                  </p>
                  <div className="nums mt-2 select-all text-lg font-bold">{link.split("/?")[0].replace("http://", "")}</div>
                  <div className="nums mt-1 text-paper/80">
                    Code <span className="select-all text-lg font-bold text-paper">{info.code}</span>
                  </div>
                  {info.links.length > 1 ? (
                    <p className="nums mt-2 text-[13px] text-paper/60">
                      If that doesn’t open, try{" "}
                      {info.links.slice(1).map((l) => l.split("/?")[0].replace("http://", "")).join(" or ")}
                    </p>
                  ) : null}
                </div>
              ) : (
                <Notice tone="warn">
                  This computer isn’t on a network. Join a Wi-Fi network or a phone’s hotspot, and the address shows here.
                </Notice>
              )}
              <p role="status" className="font-semibold">
                {devices === 0 ? "Nothing connected yet" : devices === 1 ? "1 device connected" : `${devices} devices connected`}
              </p>
              <div className="flex flex-wrap gap-2">
                <Button off={busy || (!devices && "Connect a watch or phone first")} onClick={() => void change(testReferee, "Test sent")}>
                  Send a test
                </Button>
                <Button look="ghost" onClick={() => window.open(info.local_link, "scorejury_referee", "width=400,height=440")}>
                  Try it here
                </Button>
                <Button
                  look="ghost"
                  title="Devices using the old code are cut off"
                  off={busy}
                  onClick={() => void change(newRefereeCode, "New code made")}
                >
                  New code
                </Button>
              </div>
              <p className="text-pretty text-[13px] text-paper/60">
                Set the device’s screen to stay on: once it sleeps, calls don’t show. Android also buzzes, with one long
                buzz for a point, two for a wide and three short ones for off the post.
              </p>
            </div>
          </div>
        ) : null}
      </div>
    </section>
  );
}
