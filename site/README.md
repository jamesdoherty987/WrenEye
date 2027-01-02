# scorejury.com

Marketing site for Scorejury. Vite + React + Tailwind v4 + Motion, pre-rendered to static HTML at build time (`scripts/prerender.mjs`) so the full page is in the HTML for search engines and link previews.

```bash
npm install
npm run dev      # http://localhost:5173
npm run build    # → dist/
npm run preview
```

Copy lives in the components under `src/components/`; FAQ and the contact email are in `src/content.ts` (the FAQ also feeds the FAQPage structured data).

## Clips

The videos in `public/clips/` are simulated shots: rendered on a computer-made pitch, with Scorejury's tracking from the pitch tests drawn on top. `src/shots.ts` says which ones are shown and their captions. `scripts/make-clips.py` makes them, and needs `tools/render_pitch_demo.py` and the shots in `samples/pitch_tests/`.

## Deploy (Vercel)

1. Push the repo to GitHub, then in Vercel: **Add New → Project → import the repo**.
2. Set **Root Directory** to `site`. Everything else is read from `vercel.json`.
3. **Settings → Domains**: add `scorejury.com` and `www.scorejury.com`, and set the DNS records Vercel shows at your registrar. In Vercel, set `scorejury.com` to Production and `www.scorejury.com` to redirect (308) to `scorejury.com`.
4. After it's live: add the site in Google Search Console and submit `https://scorejury.com/sitemap.xml`.

If the page content changes, bump `<lastmod>` in `public/sitemap.xml`.
