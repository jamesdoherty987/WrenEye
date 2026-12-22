// Renders the page to static HTML after `vite build`, so crawlers and
// link previews get the full content without running JavaScript.
import { readFile, writeFile, rm } from "node:fs/promises";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const { render, faqJsonLd } = await import(`${root}dist-ssr/entry-server.js`);

const file = `${root}dist/index.html`;
const html = (await readFile(file, "utf8"))
  .replace("<!--app-->", render())
  .replace(
    "<!--faq-ld-->",
    `<script type="application/ld+json">${JSON.stringify(faqJsonLd)}</script>`,
  );

if (html.includes("<!--app-->")) throw new Error("prerender: placeholder not replaced");
await writeFile(file, html);
await rm(`${root}dist-ssr`, { recursive: true, force: true });
console.log("prerendered dist/index.html");
