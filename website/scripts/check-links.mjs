// Checks every internal link, asset and anchor in dist/. External links are only listed as a count.
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../dist", import.meta.url));
const pages = readdirSync(root, { recursive: true }).filter((file) => file.endsWith(".html"));
const html = new Map();
const read = (file) => {
  if (!html.has(file)) html.set(file, readFileSync(file, "utf8"));
  return html.get(file);
};

const problems = pages.length ? [] : ["dist/ has no pages; run pnpm build"];
let internal = 0;
const external = new Set();

for (const page of pages) {
  const file = join(root, page);
  const route = `/${page.replaceAll("\\", "/").replace(/index\.html$/, "")}`;
  for (const [, , value] of read(file).matchAll(/\s(href|src)="([^"]*)"/g)) {
    if (/^(data:|mailto:)/.test(value)) continue;
    const url = new URL(
      value.replaceAll("&#38;", "&").replaceAll("&amp;", "&"),
      `http://site${route}`,
    );
    if (url.host !== "site") {
      external.add(url.href);
      continue;
    }
    internal += 1;
    const path = decodeURIComponent(url.pathname);
    const target = join(root, path.endsWith("/") ? `${path}index.html` : path);
    if (!existsSync(target)) {
      problems.push(`${route}: ${value} does not exist`);
    } else if (url.hash && target.endsWith(".html")) {
      const id = decodeURIComponent(url.hash.slice(1));
      if (!read(target).includes(`id="${id}"`)) problems.push(`${route}: ${value} has no anchor`);
    }
  }
}

console.log(`${pages.length} pages, ${internal} internal links, ${external.size} external URLs`);
if (problems.length) {
  console.error(problems.join("\n"));
  process.exit(1);
}
