import type { Matrix34, Vec3 } from "../../types";

/** Inside faces of the posts, and what the drawings share. Metres. */
export const HALF = 3.25;
export const POST_W = 0.15;
export const BALL_R = 0.11;
export const COLOR = { tracked: "#f2c14e", truth: "#edf0ea", plane: "#5fd68a", bad: "#f0736a" };

/** Pictures apart that still count as one stretch of tracking. */
const GAP = 8;

export type Show = { plane: boolean; tracked: boolean; truth: boolean };

/** The path up to `frame`, cut where the ball was lost. */
export function stretches(path: (Vec3 | null)[], frame: number): Vec3[][] {
  const out: Vec3[][] = [];
  let last = -Infinity;
  for (let i = 0; i <= Math.min(frame, path.length - 1); i++) {
    const p = path[i];
    if (!p) continue;
    if (i - last > GAP) out.push([]);
    out[out.length - 1].push(p);
    last = i;
  }
  return out;
}

const NEAR = 0.15;

/** Draws world shapes over one camera's picture. */
export class Painter {
  constructor(
    private c: CanvasRenderingContext2D,
    private P: Matrix34,
    /** Canvas pixels per picture pixel. */
    private k: number,
  ) {}

  private eye([x, y, z]: Vec3): Vec3 {
    return this.P.map((r) => r[0] * x + r[1] * y + r[2] * z + r[3]) as Vec3;
  }
  private flat([u, v, w]: Vec3): [number, number] {
    return [(u / w) * this.k, (v / w) * this.k];
  }

  /** Straight edges, cut where they pass behind the camera. */
  private trace(points: Vec3[], closed: boolean) {
    const eye = points.map((p) => this.eye(p));
    const { c } = this;
    c.beginPath();
    let pen = false;
    const n = eye.length;
    for (let i = 0; i < (closed ? n : n - 1); i++) {
      let a = eye[i];
      let b = eye[(i + 1) % n];
      if (a[2] < NEAR && b[2] < NEAR) {
        pen = closed && pen;
        continue;
      }
      const cut = (p: Vec3, q: Vec3) => {
        const t = (NEAR - p[2]) / (q[2] - p[2]);
        return p.map((v, j) => v + t * (q[j] - v)) as Vec3;
      };
      const leaves = b[2] < NEAR;
      if (a[2] < NEAR) a = cut(a, b);
      if (leaves) b = cut(b, a);
      const [x0, y0] = this.flat(a);
      if (pen) c.lineTo(x0, y0);
      else c.moveTo(x0, y0);
      c.lineTo(...this.flat(b));
      pen = closed || !leaves;
    }
    if (closed) c.closePath();
  }

  line(points: Vec3[], color: string, width: number, dash: number[] = []) {
    if (points.length < 2) return;
    const { c } = this;
    c.save();
    c.setLineDash(dash);
    c.lineJoin = c.lineCap = "round";
    this.trace(points, false);
    c.strokeStyle = color;
    c.lineWidth = width;
    c.stroke();
    c.restore();
  }

  fill(points: Vec3[], color: string, alpha: number) {
    const { c } = this;
    c.save();
    this.trace(points, true);
    c.globalAlpha = alpha;
    c.fillStyle = color;
    c.fill();
    c.restore();
  }

  /** Where a ball is in the picture, and how big. */
  ball(p: Vec3): { x: number; y: number; r: number } | null {
    const e = this.eye(p);
    if (e[2] < NEAR) return null;
    const [x, y] = this.flat(e);
    // The first row also holds the picture's middle, times the way the camera looks
    const [a, , look] = this.P;
    const middle = a[0] * look[0] + a[1] * look[1] + a[2] * look[2];
    const f = Math.hypot(a[0] - middle * look[0], a[1] - middle * look[1], a[2] - middle * look[2]);
    return { x, y, r: (this.k * f * BALL_R) / e[2] };
  }

  ring(p: Vec3, color: string, width: number, least = 0, grow = 1) {
    const b = this.ball(p);
    if (!b) return;
    const { c } = this;
    c.beginPath();
    c.arc(b.x, b.y, Math.max(least, b.r * grow), 0, 7);
    c.strokeStyle = color;
    c.lineWidth = width;
    c.stroke();
  }

  /** The goal line's wall, from the crossbar up. */
  plane(top: number, color: string, glow: number, px: number, edgeOn: boolean) {
    const wall: Vec3[] = [
      [-HALF, 0, 0],
      [HALF, 0, 0],
      [HALF, top, 0],
      [-HALF, top, 0],
    ];
    this.fill(wall, color, edgeOn ? 0.05 + 0.12 * glow : 0.1 + 0.32 * glow);
    if (edgeOn) {
      // Seen from beside the goal the wall is nearly a line, so its far edge is what counts
      const far = this.eye(wall[0])[2] > this.eye(wall[1])[2] ? wall[0] : wall[1];
      return this.line([far, [far[0], top, 0]], color, 2 * px);
    }
    for (let i = 1; i < 6; i++) {
      const x = -HALF + (i * 2 * HALF) / 6;
      this.line([[x, 0, 0], [x, top, 0]], `${color}38`, px);
    }
    for (let y = 1; y < top; y++) this.line([[-HALF, y, 0], [HALF, y, 0]], `${color}38`, px);
    this.line([wall[3], wall[0], wall[1], wall[2]], color, 2 * px);
  }
}
