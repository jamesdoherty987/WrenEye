// Films the app being set up, from opening it to the first call.
//   node tools/film/make_walkthrough.js <out.mp4> [http://127.0.0.1:8787]
// Run it against a copy of Scorejury: it marks posts and changes the goal setting.
// Needs Playwright and ffmpeg.
const { chromium } = require("playwright");
const fs = require("fs"), os = require("os"), path = require("path"), { execFileSync } = require("child_process");

const [, , out, url = "http://127.0.0.1:8787"] = process.argv;
const W = 1600, H = 900, FPS = 25;
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));

(async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "walk-"));
  const browser = await chromium.launch({ args: ["--use-gl=swiftshader", "--enable-unsafe-swiftshader"] });
  const page = await browser.newPage({ viewport: { width: W, height: H - 84 }, deviceScaleFactor: 1.2 });
  await page.addInitScript(() => {
    addEventListener("DOMContentLoaded", () => {
      const dot = document.createElement("div");
      dot.innerHTML = '<svg width="30" height="30" viewBox="0 0 24 24"><path d="M4 2l15 11.5-6.6.9 3.8 7.3-3 1.5-3.7-7.4L4.6 20z" fill="#fff" stroke="#000" stroke-width="1.4"/></svg>';
      dot.style.cssText = "position:fixed;left:0;top:0;z-index:99999;pointer-events:none;transform:translate(700px,500px)";
      document.body.append(dot);
      addEventListener("mousemove", (e) => (dot.style.transform = `translate(${e.clientX - 5}px,${e.clientY - 3}px)`), true);
      addEventListener("mousedown", (e) => {
        const r = document.createElement("div");
        r.style.cssText = `position:fixed;z-index:99998;pointer-events:none;left:${e.clientX - 24}px;top:${e.clientY - 24}px;width:48px;height:48px;border:3px solid #5fd68a;border-radius:50%`;
        document.body.append(r);
        r.animate([{ transform: "scale(.2)", opacity: 1 }, { transform: "scale(1)", opacity: 0 }], 450).onfinish = () => r.remove();
      }, true);
    });
  });

  // Pictures as they change, each with its time and the words under it
  const shots = [];
  let words = ["", ""], step = "", speed = 1, clock = 0, last = null, filming = false;
  const cdp = await page.context().newCDPSession(page);
  cdp.on("Page.screencastFrame", ({ data, metadata, sessionId }) => {
    void cdp.send("Page.screencastFrameAck", { sessionId }).catch(() => undefined);
    if (last !== null && filming) clock += Math.min(metadata.timestamp - last, 1.5) / speed;
    last = metadata.timestamp;
    if (!filming) return;
    const name = path.join(dir, `${String(shots.length).padStart(5, "0")}.jpg`);
    fs.writeFileSync(name, Buffer.from(data, "base64"));
    shots.push({ name, at: clock, words, step });
  });
  const say = (n, head, line) => { step = n; words = [head, line]; };

  let at = [700, 500];
  const glide = async (x, y, ms = 650) => {
    const n = Math.round(ms / 25), [x0, y0] = at;
    for (let i = 1; i <= n; i++) {
      const t = i / n, e = t * t * (3 - 2 * t);
      await page.mouse.move(x0 + (x - x0) * e, y0 + (y - y0) * e);
      await sleep(22);
    }
    at = [x, y];
  };
  const tap = async (target, hold = 450) => {
    const l = typeof target === "string" ? page.getByRole("button", { name: target }).first() : target;
    await l.scrollIntoViewIfNeeded();
    await l.waitFor();
    for (let i = 0; i < 200 && (await l.getAttribute("aria-disabled")) === "true"; i++) await sleep(100);
    const b = await l.boundingBox();
    await glide(b.x + b.width / 2, b.y + b.height / 2);
    await sleep(180);
    await page.mouse.down();
    await page.mouse.up();
    await sleep(hold);
  };
  const post = (p, body) => page.evaluate(([p, body]) => fetch(p, { method: "POST", headers: { "content-type": "application/json" }, body: body && JSON.stringify(body) }).then((r) => r.ok), [p, body]);

  await page.goto(url + "/#watch");
  await sleep(2500);
  await post("/api/source", { mode: "demo", demo: "demo_pitch_point" });
  await page.goto(url + "/#setup");
  await page.reload();
  await sleep(2500);
  await cdp.send("Page.startScreencast", { format: "jpeg", quality: 92, everyNthFrame: 1 });
  await sleep(400);
  filming = true;

  say("1", "Open the cameras", "Plug both in and press Use my cameras. A demo clip stands in for them here.");
  await sleep(2200);
  await tap(page.getByRole("button", { name: /Practise on a demo clip/ }), 2200);

  say("2", "Print the board and hold it up", "Every lens bends the picture a little. In Settings, Scorejury measures by how much.");
  await tap(page.locator('a[href="#settings"]').first(), 900);
  await tap(page.getByRole("button", { name: /Lens calibration/ }), 1800);
  await tap(page.getByRole("button", { name: /Practise with sample clips/ }), 1600);
  const auto = page.getByRole("button", { name: /Take the pictures for me/ });
  await auto.evaluate((el) => el.closest("section").querySelector("h3:nth-of-type(1)") && el.scrollIntoView({ block: "center", behavior: "smooth" }));
  await sleep(900);
  await tap(auto, 300);
  say("2", "It takes the pictures by itself", "Hold the board still, then move it somewhere new. The squares show where it has been.");
  await sleep(3500);
  speed = 5;
  for (let i = 0; i < 900; i++) {
    const s = await page.evaluate(() => fetch("/api/calib/lens/status").then((r) => r.json()));
    if (!s.auto || Math.min(s.captures.left, s.captures.right) >= 14) break;
    await sleep(300);
  }
  speed = 1;
  await sleep(500);
  if (await page.getByRole("button", { name: /Stop taking pictures/ }).count()) await tap(page.getByRole("button", { name: /Stop taking pictures/ }));
  say("2", "Both lenses measured", "Under 1 pixel of error is good. The pictures are straightened from now on.");
  await tap(page.getByRole("button", { name: "Measure", exact: true }).nth(0), 1200);
  await tap(page.getByRole("button", { name: "Measure", exact: true }).nth(1), 1200);
  await page.mouse.wheel(0, 500);
  await sleep(3200);
  await page.mouse.wheel(0, -900);
  await tap(page.getByRole("button", { name: /Stop practising/ }), 900);

  say("3", "Say which goal it is", "The sizes of a full-size GAA goal are built in.");
  await tap(page.locator('a[href="#setup"]').first(), 900);
  await tap("Next", 500);
  await tap("Next", 900);
  await tap(page.getByText("Full-size GAA").first(), 1700);
  await tap(page.getByRole("button", { name: /Save and continue/ }), 900);

  say("4", "Mark the posts", "Tap each post twice in both pictures. The marks then move onto its edges by themselves.");
  await tap(page.getByRole("button", { name: /Start marking|Mark them again/ }), 900);
  const marks = [["Left", 393, 1262], ["Left", 396, 806], ["Left", 449, 20], ["Left", 404, 136],
    ["Right", 407, 1262], ["Right", 404, 806], ["Right", 351, 20], ["Right", 396, 136]];
  for (const [side, x, y] of marks) {
    const b = await page.getByAltText(`${side} camera`).boundingBox();
    await glide(b.x + (x / 800) * b.width, b.y + (y / 1280) * b.height, 600);
    await sleep(350);
    await page.mouse.down();
    await page.mouse.up();
    await sleep(380);
  }
  await sleep(1300);
  await tap(page.getByRole("button", { name: /Save posts/ }), 1300);
  await tap(page.getByRole("button", { name: /Finish/ }), 1300);

  say("5", "Make a call", "At a match it watches by itself. Here, one press checks the clip.");
  await tap(page.getByRole("button", { name: /Make the call/ }), 600);
  speed = 3;
  for (let i = 0; i < 480; i++) {
    if ((await page.evaluate(() => fetch("/api/state").then((r) => r.json()))).phase === "replay") break;
    await sleep(250);
  }
  speed = 1;
  say("5", "The call, with the replay", "It slows down at the line and shows where the ball crossed.");
  await sleep(9000);
  filming = false;
  await cdp.send("Page.stopScreencast");
  await browser.close();

  // Lay each picture over its words, at a steady rate
  const draw = await chromium.launch();
  const p2 = await draw.newPage({ viewport: { width: 1920, height: 1080 } });
  const font = path.join(process.env.SCOREJURY_WEB || path.join(__dirname, "../../web"), "node_modules/@fontsource-variable/archivo/files/archivo-latin-standard-normal.woff2");
  const strip = async (n, [head, line], file) => {
    await p2.setContent(`<style>@font-face{font-family:A;src:url(data:font/woff2;base64,${fs.readFileSync(font).toString("base64")});font-weight:100 900;font-stretch:62% 125%}
      body{margin:0;background:#0a0b0a;color:#f4f5f1;font-family:A;height:101px;display:flex;align-items:center;gap:26px;padding:0 40px;border-top:2px solid #2a2f2a;box-sizing:border-box}
      b{font-size:34px;font-weight:800;font-stretch:125%;white-space:nowrap}i{font-style:normal;background:#5fd68a;color:#0a0b0a;font-weight:800;font-size:26px;width:48px;height:48px;display:grid;place-items:center;flex:none}
      span{font-size:25px;opacity:.75;white-space:nowrap}</style><i>${n}</i><b>${head}</b><span>${line}</span>`);
    await p2.evaluate(() => document.fonts.ready);
    await p2.screenshot({ path: file, clip: { x: 0, y: 0, width: 1920, height: 101 } });
  };
  const strips = new Map(), parts = [];
  for (const s of shots) {
    const key = s.words.join("|") + s.step;
    if (!strips.has(key)) {
      const file = path.join(dir, `words${strips.size}.png`);
      await strip(s.step, s.words, file);
      strips.set(key, file);
      parts.push({ file, list: [] });
    }
    parts[parts.length - 1].list.push(s);
  }
  await draw.close();
  const done = parts.map((part, k) => {
    const end = parts[k + 1]?.list[0].at ?? clock + 1.5, list = path.join(dir, `part${k}.txt`), mp4 = path.join(dir, `part${k}.mp4`);
    fs.writeFileSync(list, part.list.map((s, i) => `file '${s.name}'\nduration ${Math.max(0.001, (part.list[i + 1]?.at ?? end) - s.at).toFixed(4)}`).join("\n") + `\nfile '${part.list.at(-1).name}'\n`);
    execFileSync("ffmpeg", ["-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", list, "-loop", "1", "-i", part.file, "-filter_complex",
      `[0:v]fps=${FPS},scale=1920:979[a];[a]pad=1920:1080:0:0[b];[b][1:v]overlay=0:979:shortest=1,format=yuv420p`,
      "-t", String(end - part.list[0].at), "-c:v", "libx264", "-preset", "slow", "-crf", "21", mp4]);
    return `file '${mp4}'`;
  });
  fs.writeFileSync(path.join(dir, "all.txt"), done.join("\n"));
  execFileSync("ffmpeg", ["-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", path.join(dir, "all.txt"), "-c", "copy", "-movflags", "+faststart", out]);
  fs.rmSync(dir, { recursive: true });
  console.log(`${shots.length} pictures, ${clock.toFixed(1)} s`);
})().catch((e) => { console.error(e); process.exit(1); });
