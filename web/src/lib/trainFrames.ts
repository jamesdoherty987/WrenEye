/** Pictures of the clip being labelled, decoded ahead of time so moving is instant. */

const KEPT = 80;
const cache = new Map<string, HTMLImageElement>();

export async function loadFrame(url: string): Promise<HTMLImageElement> {
  let img = cache.get(url);
  if (img) cache.delete(url); // put back below as the newest
  else {
    img = new Image();
    img.src = url;
  }
  cache.set(url, img);
  if (cache.size > KEPT) cache.delete(cache.keys().next().value!);
  try {
    await img.decode();
  } catch (e) {
    cache.delete(url);
    throw e;
  }
  return img;
}

export function preload(urls: string[]) {
  for (const url of urls) void loadFrame(url).catch(() => undefined);
}
