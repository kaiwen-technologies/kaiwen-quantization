import { glob } from "astro/loaders";
import { z } from "astro/zod";
import { defineCollection } from "astro:content";

/** Navigation groups, in display order. */
export const sections = ["Start", "Guides", "Reference", "Project"] as const;

const docs = defineCollection({
  loader: glob({ base: "./src/content/docs", pattern: "**/*.{md,mdx}" }),
  schema: z.object({
    title: z.string(),
    description: z.string(),
    section: z.enum(sections),
    order: z.number(),
  }),
});

/** Repository files published as they are, so that each has a single source. */
const project = defineCollection({
  loader: glob({
    base: "..",
    pattern: ["CHANGELOG.md", "CONTRIBUTING.md", "SECURITY.md"],
    generateId: ({ entry }) => entry.replace(".md", "").toLowerCase(),
  }),
});

export const collections = { docs, project };
