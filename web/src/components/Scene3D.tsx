import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { callInfo } from "../callLabels";
import type { Vec3 } from "../types";
import { cx } from "./ui";
import { BALL_R, COLOR, type Show } from "./tests/draw";

const VIEWS = [
  { id: "corner", title: "Corner" },
  { id: "front", title: "From the pitch" },
  { id: "behind", title: "From behind" },
  { id: "side", title: "Along the line" },
  { id: "above", title: "Above" },
] as const;
type View = (typeof VIEWS)[number]["id"];

/** Metres, with the crossbar (and the goal cameras) at height 0. */
export type Goal = { half: number; postW: number; top: number; ground: number };
export type Flight = {
  call: string | null | undefined;
  path: (Vec3 | null)[];
  cross: Vec3 | null;
  crossFrame: number | null;
};

const v3 = (p: Vec3) => new THREE.Vector3(...p);

/** The goal, its wall and the flight, to turn around with the mouse. */
export default function Scene3D({
  goal,
  truth,
  track,
  frame,
  show,
  className,
}: {
  goal: Goal;
  /** Where the ball really was, when that's known. */
  truth: Vec3[];
  track: Flight | null;
  frame: number;
  show: Show;
  className?: string;
}) {
  const box = useRef<HTMLDivElement>(null);
  const stage = useRef<ReturnType<typeof build> | null>(null);
  const [view, setView] = useState<View | null>("corner");
  const [broken, setBroken] = useState(false);

  useEffect(() => {
    try {
      stage.current = build(box.current!, goal, truth, track, () => setView(null));
      stage.current.look("corner", false);
      setView("corner");
    } catch {
      setBroken(true); // no WebGL on this computer
    }
    return () => {
      stage.current?.dispose();
      stage.current = null;
    };
  }, [goal, truth, track]);

  useEffect(() => stage.current?.update(frame, show), [frame, show, goal, truth, track]);

  return (
    <figure className={cx("relative min-h-0 overflow-hidden bg-ink-950", className)}>
      <div ref={box} className="absolute inset-0 cursor-grab touch-none active:cursor-grabbing" />
      {broken ? (
        <p className="absolute inset-0 grid place-items-center px-6 text-center text-paper/60">
          This browser can’t show 3D. The other views still work.
        </p>
      ) : (
        <div role="group" aria-label="View from" className="absolute inset-x-2.5 top-2.5 flex flex-wrap gap-px">
          {VIEWS.map((v) => (
            <button
              key={v.id}
              type="button"
              aria-pressed={view === v.id}
              onClick={() => {
                setView(v.id);
                stage.current?.look(v.id, true);
              }}
              className={cx(
                "h-6 px-2 text-[11px] font-bold uppercase tracking-[0.06em] transition-colors",
                view === v.id ? "bg-paper text-ink-900" : "bg-ink-900/85 text-paper/70 hover:text-paper",
              )}
            >
              {v.title}
            </button>
          ))}
        </div>
      )}
    </figure>
  );
}

function build(host: HTMLDivElement, goal: Goal, truth: Vec3[], track: Flight | null, onTurn: () => void) {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(2, devicePixelRatio));
  host.appendChild(renderer.domElement);
  const stage = new THREE.Scene();
  // Metres here have the field at +z and the right post at +x, as seen from behind
  // the goal. 3D space is the other way round, so everything is built in a mirror.
  const scene = new THREE.Group();
  scene.scale.x = -1;
  stage.add(scene);
  stage.background = new THREE.Color("#0b0e0c");
  stage.fog = new THREE.Fog("#0b0e0c", 26 * (goal.half / 3.25), 70 * (goal.half / 3.25));
  const camera = new THREE.PerspectiveCamera(38, 1, 0.02, 200);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.maxDistance = 60 * (goal.half / 3.25);
  controls.minDistance = 1.5 * (goal.half / 3.25);
  controls.maxPolarAngle = Math.PI / 2 + 0.06;

  const { half: HALF, postW: POST_W, ground } = goal;
  const POST_X = HALF + POST_W / 2;
  // Everything else grows with the goal, from the small rig to full size
  const unit = HALF / 3.25;
  const cross = track?.cross ?? null;
  const callColor = callInfo(track?.call).hex;
  const top = Math.max(goal.top, cross ? cross[1] + 0.8 * unit : 0);
  const middle = new THREE.Vector3(0, Math.min(top, 14 * unit) * 0.36, 0);

  // Ground and its white lines
  const grass = new THREE.Mesh(
    new THREE.PlaneGeometry(160, 160),
    new THREE.MeshBasicMaterial({ color: "#1a3a28" }),
  );
  grass.rotation.x = -Math.PI / 2;
  grass.position.y = ground;
  scene.add(grass);
  const lines = (points: number[], color: string, opacity = 1) => {
    const g = new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(points, 3));
    const l = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity, depthWrite: opacity === 1 }));
    scene.add(l);
    return l;
  };
  const chalk: number[] = [];
  const g = ground + 0.02 * unit;
  const run = (...at: [number, number][]) =>
    at.slice(1).forEach(([x, z], i) => chalk.push(at[i][0] * unit, g, at[i][1] * unit, x * unit, g, z * unit));
  run([-40, 0], [40, 0]);
  run([-7, 0], [-7, 4.5], [7, 4.5], [7, 0]);
  run([-9.5, 0], [-9.5, 13], [9.5, 13], [9.5, 0]);
  run([-40, 20], [40, 20]);
  lines(chalk, "#c9d6cc");

  // Posts, bar and net
  const paint = new THREE.MeshStandardMaterial({ color: "#ffffff", roughness: 0.6 });
  scene.add(new THREE.HemisphereLight("#ffffff", "#5b7a66", 2.2));
  const sun = new THREE.DirectionalLight("#ffffff", 1.6);
  sun.position.set(8, 20, 14);
  scene.add(sun);
  const postTall = goal.top - ground;
  for (const s of [-1, 1]) {
    const post = new THREE.Mesh(new THREE.CylinderGeometry(POST_W / 2, POST_W / 2, postTall, 20), paint);
    post.position.set(s * POST_X, ground + postTall / 2, 0);
    scene.add(post);
    const name = letter(s < 0 ? "L" : "R");
    name.position.set(s * (POST_X + 0.55 * unit), ground + 0.55 * unit, 0);
    name.scale.setScalar(0.8 * unit);
    scene.add(name);
  }
  const barY = -0.12 * unit;
  const bar = new THREE.Mesh(new THREE.CylinderGeometry(POST_W * 0.4, POST_W * 0.4, 2 * POST_X, 16), paint);
  bar.rotation.z = Math.PI / 2;
  bar.position.y = barY;
  scene.add(bar);
  const net: number[] = [];
  for (let x = -POST_X; x <= POST_X + 0.01; x += POST_X / 12) net.push(x, ground, -1.2 * unit, x, barY, -0.9 * unit, x, barY, -0.9 * unit, x, barY, 0);
  for (let i = 0; i <= 8; i++) {
    const [y, z] = [ground + ((barY - ground) * i) / 8, (-1.2 + (0.3 * i) / 8) * unit];
    net.push(-POST_X, y, z, POST_X, y, z);
  }
  lines(net, "#ffffff", 0.16);

  // The wall that decides the call
  const wall = new THREE.Group();
  const glass = new THREE.MeshBasicMaterial({ color: COLOR.plane, transparent: true, opacity: 0.12, side: THREE.DoubleSide, depthWrite: false });
  const pane = new THREE.Mesh(new THREE.PlaneGeometry(2 * HALF, top), glass);
  pane.position.y = top / 2;
  const weave: number[] = [];
  for (let i = 0; i <= 12; i++) weave.push(-HALF + (i * HALF) / 6, 0, 0, -HALF + (i * HALF) / 6, top, 0);
  for (let y = 0; y <= top; y += 0.5 * unit) weave.push(-HALF, y, 0, HALF, y, 0);
  const mesh = lines(weave, COLOR.plane, 0.16);
  wall.add(pane, mesh);
  scene.add(wall);

  // The two goal cameras, and where each one sees the ball
  const cams = [-HALF, HALF].map((x) => {
    const cam = new THREE.Mesh(new THREE.BoxGeometry(0.16 * unit, 0.12 * unit, 0.16 * unit), new THREE.MeshStandardMaterial({ color: COLOR.bad }));
    cam.position.set(x, 0, -0.05 * unit);
    scene.add(cam);
    return cam.position;
  });
  const sight = lines(new Array(12).fill(0), COLOR.bad, 0.55);
  sight.frustumCulled = false;

  // The flight. On a small goal the ball is big, so it stays its real size
  const size3 = Math.max(0.45, unit);
  const big = unit < 0.6 ? 1 : 1.5;
  const path = track?.path ?? [];
  const spots: number[] = [];
  path.forEach((p, i) => p && spots.push(i));
  const trail = tube(spots.map((i) => v3(path[i]!)), 0.045 * size3, COLOR.tracked);
  if (trail) scene.add(trail.mesh);
  const real = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(truth.filter((p) => p[1] > ground - 0.2).map(v3)),
    new THREE.LineDashedMaterial({ color: "#ffffff", dashSize: 0.22 * unit, gapSize: 0.2 * unit, transparent: true, opacity: 0.55 }),
  );
  real.computeLineDistances();
  scene.add(real);

  const ball = new THREE.Mesh(new THREE.SphereGeometry(BALL_R * big, 28, 20), new THREE.MeshStandardMaterial({ color: "#fff4d4", emissive: COLOR.tracked, emissiveIntensity: 0.55 }));
  const ghost = new THREE.Mesh(new THREE.SphereGeometry(BALL_R * big, 24, 16), new THREE.MeshBasicMaterial({ color: "#ffffff", transparent: true, opacity: 0.35 }));
  const shade = new THREE.Mesh(new THREE.CircleGeometry(0.2, 24), new THREE.MeshBasicMaterial({ color: "#000000", transparent: true, opacity: 0.45 }));
  shade.rotation.x = -Math.PI / 2;
  scene.add(ball, ghost, shade);

  const mark = new THREE.Group();
  if (cross) {
    const ring = (r: number, w: number, color: string) =>
      new THREE.Mesh(new THREE.TorusGeometry(r, w, 10, 48), new THREE.MeshBasicMaterial({ color }));
    const hit = ring(BALL_R * big + 0.13 * size3, 0.035 * size3, callColor);
    hit.position.copy(v3(cross));
    const drop = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([v3([cross[0], 0, 0]), v3([cross[0], Math.max(0, cross[1] - BALL_R * big - 0.13 * size3), 0])]),
      new THREE.LineBasicMaterial({ color: callColor, transparent: true, opacity: 0.7 }),
    );
    mark.add(hit, drop);
    scene.add(mark);
  }

  // Draw only when something changed
  let busy = 0;
  let from: { at: THREE.Vector3; to: THREE.Vector3; start: number } | null = null;
  const draw = () => {
    busy = 0;
    if (from) {
      const t = Math.min(1, (performance.now() - from.start) / 520);
      camera.position.lerpVectors(from.at, from.to, 1 - (1 - t) ** 3);
      if (t === 1) from = null;
    }
    const moving = controls.update();
    renderer.render(stage, camera);
    if (from || moving) ask();
  };
  const ask = () => {
    busy ||= requestAnimationFrame(draw);
  };
  controls.addEventListener("change", ask);
  controls.addEventListener("start", () => {
    from = null;
    onTurn();
  });
  const size = new ResizeObserver(() => {
    const { clientWidth: w, clientHeight: h } = host;
    if (!w || !h) return;
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    ask();
  });
  size.observe(host);

  return {
    look(view: View, glide: boolean) {
      const r = Math.max(20 * unit, Math.min(top, 16 * unit) * 2.45);
      const way = { corner: [0.62, 0.3, 0.85], front: [0, 0.06, 1.05], behind: [0, 0.06, -1.05], side: [1.08, 0.05, 0.001], above: [0.001, 1.25, 0.2] }[view];
      controls.target.copy(middle);
      const to = middle.clone().add(new THREE.Vector3(...way).multiplyScalar(r));
      if (glide) from = { at: camera.position.clone(), to, start: performance.now() };
      else camera.position.copy(to);
      ask();
    },
    update(frame: number, show: Show) {
      const here = path[frame] ?? null;
      const is = truth[frame] ?? null;
      const over = !!cross && track?.crossFrame != null && frame >= track.crossFrame;
      wall.visible = show.plane;
      glass.color.set(over ? callColor : COLOR.plane);
      glass.opacity = over ? 0.12 + 0.3 * Math.max(0, 1 - (frame - track!.crossFrame!) / 30) : 0.12;
      ball.visible = show.tracked && !!here;
      if (here) ball.position.copy(v3(here));
      ghost.visible = show.truth && !!is && !(ball.visible && here && v3(here).distanceTo(v3(is)) < 0.05);
      if (is) ghost.position.copy(v3(is));
      const under = here ?? is;
      shade.visible = !!under;
      if (under) shade.position.set(under[0], ground + 0.03, under[2]);
      real.visible = show.truth;
      if (trail) {
        trail.mesh.visible = show.tracked;
        trail.upTo(spots.filter((i) => i <= frame).length);
      }
      sight.visible = ball.visible;
      if (here) {
        const at = sight.geometry.getAttribute("position") as THREE.BufferAttribute;
        cams.forEach((c, i) => {
          at.setXYZ(2 * i, c.x, c.y, c.z);
          at.setXYZ(2 * i + 1, ...here);
        });
        at.needsUpdate = true;
      }
      mark.visible = over && show.tracked;
      ask();
    },
    dispose() {
      cancelAnimationFrame(busy);
      busy = -1;
      size.disconnect();
      controls.dispose();
      scene.traverse((o) => {
        if (o instanceof THREE.Mesh || o instanceof THREE.Line) {
          o.geometry.dispose();
          for (const m of [o.material].flat()) m.dispose();
        } else if (o instanceof THREE.Sprite) {
          o.material.map?.dispose();
          o.material.dispose();
        }
      });
      renderer.dispose();
      renderer.domElement.remove();
    },
  };
}

/** A post's name, always facing you. */
function letter(text: string) {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const pen = c.getContext("2d")!;
  pen.font = "700 46px sans-serif";
  pen.textAlign = "center";
  pen.textBaseline = "middle";
  pen.fillStyle = "#edf0ea";
  pen.fillText(text, 32, 34);
  return new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), transparent: true, opacity: 0.75 }));
}

/** A round line through the points that can be drawn part of the way. */
function tube(points: THREE.Vector3[], radius: number, color: string) {
  if (points.length < 2) return null;
  const curve = new THREE.CatmullRomCurve3(points, false, "centripetal");
  curve.getPointAt = (u, to) => curve.getPoint(u, to); // evenly by picture, not by length
  const sides = 8;
  const geometry = new THREE.TubeGeometry(curve, points.length - 1, radius, sides);
  const mesh = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ color }));
  return {
    mesh,
    upTo: (count: number) => geometry.setDrawRange(0, Math.max(0, count - 1) * sides * 6),
  };
}
