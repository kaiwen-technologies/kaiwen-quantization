import { getCollection, type CollectionEntry } from "astro:content";

import { sections } from "@/content.config";

export interface NavItem {
  title: string;
  href: string;
}

export interface NavSection {
  title: string;
  items: NavItem[];
}

export type Page = {
  title: string;
  description: string;
  href: string;
  section: (typeof sections)[number];
  order: number;
  source: string;
} & (
  | { kind: "docs"; entry: CollectionEntry<"docs"> }
  | { kind: "project"; entry: CollectionEntry<"project"> }
);

const projectPages = {
  security: {
    title: "Security",
    description: "Threat model and how to report a problem.",
    order: 2,
  },
  contributing: {
    title: "Contributing",
    description: "Set up, test and submit changes.",
    order: 3,
  },
  changelog: { title: "Changelog", description: "What changed in each version.", order: 4 },
};

export const repository = "https://github.com/kaiwen-technologies/kaiwen-quantization";

/** Every page in reading order. */
export async function getPages(): Promise<Page[]> {
  const docs = (await getCollection("docs")).map((entry): Page => {
    const slug = entry.id === "index" ? "" : `${entry.id}/`;
    return {
      ...entry.data,
      kind: "docs",
      entry,
      href: `/${slug}`,
      source: `website/${entry.filePath}`,
    };
  });
  const project = (await getCollection("project")).map((entry): Page => {
    const meta = projectPages[entry.id as keyof typeof projectPages];
    return {
      ...meta,
      kind: "project",
      entry,
      section: "Project",
      href: `/${entry.id}/`,
      source: `${entry.id.toUpperCase()}.md`,
    };
  });
  return [...docs, ...project].sort(
    (a, b) => sections.indexOf(a.section) - sections.indexOf(b.section) || a.order - b.order,
  );
}

export function toNavigation(pages: Page[]): NavSection[] {
  return sections.map((title) => ({
    title,
    items: pages
      .filter((page) => page.section === title)
      .map((page) => ({ title: page.title, href: page.href })),
  }));
}
