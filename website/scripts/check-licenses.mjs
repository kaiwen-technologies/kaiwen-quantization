// Lists the licenses of all installed packages and fails on any that has not been accepted.
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const accepted = new Set([
  "0BSD",
  "Apache-2.0",
  "BlueOak-1.0.0",
  "BSD-2-Clause",
  "BSD-3-Clause",
  "CC-BY-4.0",
  "CC0-1.0",
  "ISC",
  "MIT",
  "MIT-0",
  "MPL-2.0",
  "Python-2.0",
  "Unlicense",
]);

// Prebuilt image library that Astro uses while building. It is not part of the published site.
const buildOnly = /^@img\/sharp-/;

const store = fileURLToPath(new URL("../node_modules/.pnpm", import.meta.url));
const licenses = new Map();

function add(directory) {
  const file = join(directory, "package.json");
  if (!existsSync(file)) return;
  const { name, version, license, licenses: old } = JSON.parse(readFileSync(file, "utf8"));
  if (!name || !version) return;
  const value = license?.type ?? license ?? old?.map((item) => item.type).join(" OR ") ?? "missing";
  licenses.set(`${name}@${version}`, String(value));
}

for (const entry of readdirSync(store)) {
  const modules = join(store, entry, "node_modules");
  if (!existsSync(modules)) continue;
  for (const name of readdirSync(modules)) {
    if (!name.startsWith("@")) add(join(modules, name));
    else for (const scoped of readdirSync(join(modules, name))) add(join(modules, name, scoped));
  }
}

/** Every part of an AND must be accepted, and at least one part of an OR. */
function isAccepted(expression) {
  return expression
    .replace(/[()]/g, "")
    .split(" AND ")
    .every((group) => group.split(" OR ").some((id) => accepted.has(id.trim())));
}

const counts = Object.groupBy(licenses.values(), (license) => license);
for (const [license, items] of Object.entries(counts)) console.log(`${items.length}\t${license}`);

const rejected = [...licenses].filter(
  ([name, license]) => !isAccepted(license) && !buildOnly.test(name),
);
if (licenses.size === 0) throw new Error("no installed packages found; run pnpm install");
if (rejected.length) {
  console.error(rejected.map(([name, license]) => `not accepted: ${name} (${license})`).join("\n"));
  process.exit(1);
}
