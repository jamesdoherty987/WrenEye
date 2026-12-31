// Turns the pictures from tools/render_explainer.py into the finished film.
//   node tools/film/make_film.js <folder of pictures> <out.mp4> [first,frames,to,save,as,png]
// Needs Playwright and ffmpeg, and `npm install` in web/ for the font.
const { chromium } = require("playwright");
const fs = require("fs"), path = require("path"), http = require("http"), { spawn } = require("child_process");

const [, , dir, out, stills] = process.argv;
const root = path.resolve(__dirname, "../..");
const web = process.env.WRENEYE_WEB || path.join(root, "web");
const extra = {
  "/": path.join(__dirname, "explainer.html"),
  "/font.woff2": path.join(web, "node_modules/@fontsource-variable/archivo/files/archivo-latin-standard-normal.woff2"),
};
// The mark, taken from the app so there is one drawing of it
const mark = fs.readFileSync(path.join(root, "web/src/components/Logo.tsx"), "utf8").match(/viewBox="([^"]+)"[^]*? d="([^"]+)"/);
const logo = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="${mark[1]}" width="1304" height="461"><path fill="#f4f5f1" fill-rule="evenodd" d="${mark[2]}"/></svg>`;
const types = { ".html": "text/html", ".svg": "image/svg+xml", ".jpg": "image/jpeg", ".json": "application/json", ".woff2": "font/woff2" };

(async () => {
  const server = http.createServer((q, r) => {
    if (q.url === "/logo.svg") return r.writeHead(200, { "content-type": types[".svg"] }).end(logo);
    const file = extra[q.url] || path.join(dir, path.basename(q.url));
    if (!fs.existsSync(file)) return r.writeHead(404).end();
    r.writeHead(200, { "content-type": types[path.extname(file)] || "" });
    fs.createReadStream(file).pipe(r);
  }).listen(0, "127.0.0.1");
  await new Promise((ok) => server.once("listening", ok));
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
  page.on("console", (m) => console.log(m.text()));
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  const n = await page.evaluate("ready");
  const frame = async (i, type) => {
    const url = await page.evaluate(([i, type]) => { draw(i); return document.getElementById("c").toDataURL(type, 0.95); }, [i, type]);
    return Buffer.from(url.split(",")[1], "base64");
  };
  if (stills) {
    for (const i of stills.split(",")) fs.writeFileSync(`${out}-${i}.png`, await frame(+i, "image/png"));
  } else {
    const ff = spawn("ffmpeg", ["-v", "error", "-y", "-f", "image2pipe", "-c:v", "mjpeg", "-r", "25", "-i", "-", "-c:v", "libx264",
      "-preset", "slow", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], { stdio: ["pipe", "inherit", "inherit"] });
    for (let i = 0; i < n; i++) if (!ff.stdin.write(await frame(i, "image/jpeg"))) await new Promise((ok) => ff.stdin.once("drain", ok));
    ff.stdin.end();
    await new Promise((ok) => ff.once("close", ok));
  }
  console.log(`${n} pictures, ${(n / 25).toFixed(1)} s`);
  await browser.close();
  server.close();
})();
