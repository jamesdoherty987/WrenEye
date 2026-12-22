import { Heading } from "./Heading";

type Call = { title: string; body: string; color: string; ball: [number, number]; bounce?: [number, number] };

const CALLS: Call[] = [
  { title: "Point", body: "Over the bar, between the posts.", color: "var(--color-pitch)", ball: [50, 22] },
  { title: "Wide", body: "Crossed the line outside the posts.", color: "var(--color-wide)", ball: [86, 30] },
  { title: "Off the post", body: "Came back off the upright.", color: "var(--color-post)", ball: [68, 36], bounce: [84, 60] },
  { title: "Still in play", body: "Never crossed the line.", color: "rgba(255,255,255,0.6)", ball: [40, 66] },
];

export function Calls() {
  return (
    <section className="py-20 sm:py-28">
      <div className="mx-auto max-w-6xl px-5 sm:px-8">
        <Heading>Four calls. No arguments.</Heading>

        <div className="mt-12 grid grid-cols-2 border-t border-l border-white/15 lg:grid-cols-4">
          {CALLS.map((c) => (
            <article key={c.title} className="border-r border-b border-white/15 p-5 sm:p-7">
              <Glyph call={c} />
              <h3 className="mt-6 text-[17px] font-bold tracking-[-0.01em] sm:text-[19px]" style={{ color: c.color }}>{c.title}</h3>
              <p className="mt-1 text-[14px] leading-snug text-white/55">{c.body}</p>
            </article>
          ))}
        </div>
      </div>
    </section>
  );
}

function Glyph({ call }: { call: Call }) {
  const [bx, by] = call.ball;
  return (
    <svg viewBox="0 0 100 80" className="h-14 w-auto sm:h-16" aria-hidden>
      <line x1="4" x2="96" y1="74" y2="74" stroke="white" strokeOpacity="0.25" />
      <g stroke="white" strokeOpacity="0.85" strokeWidth="2.6">
        <line x1="30" y1="74" x2="30" y2="8" />
        <line x1="70" y1="74" x2="70" y2="8" />
        <line x1="30" y1="46" x2="70" y2="46" />
      </g>
      {call.bounce && (
        <path d={`M${bx} ${by} L${call.bounce[0]} ${call.bounce[1]}`} stroke={call.color} strokeWidth="1.5" strokeDasharray="2 3" />
      )}
      <circle cx={bx} cy={by} r="5" fill={call.color} />
    </svg>
  );
}
