import { readdirSync } from "node:fs";
import { join } from "node:path";

import AxeBuilder from "@axe-core/playwright";
import { expect, type Page, test } from "@playwright/test";

const routes = readdirSync("dist", { recursive: true, encoding: "utf8" })
  .filter((file) => file.endsWith("index.html"))
  .map((file) => `/${join(file, "..").replaceAll("\\", "/")}/`.replace("/./", "/"));

test.beforeEach(({ page }) => {
  page.on("pageerror", (error) => {
    throw error;
  });
});

/** Opens a page and waits until its interactive parts respond. */
async function open(page: Page, path: string) {
  await page.goto(path);
  await expect(page.locator("astro-island[ssr]")).toHaveCount(0);
}

test("every page opens directly, survives a refresh and fits the screen", async ({ page }) => {
  expect(routes.length).toBeGreaterThan(15);
  for (const route of routes) {
    const response = await page.goto(route);
    expect(response?.status(), route).toBe(200);
    await expect(page.locator("h1"), route).toHaveCount(1);
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
    );
    expect(overflow, `${route} scrolls sideways`).toBeLessThanOrEqual(0);
  }
  await page.reload();
  await expect(page.locator("h1")).toBeVisible();
});

test("unknown addresses show the 404 page", async ({ page }) => {
  const response = await page.goto("/does-not-exist/");
  expect(response?.status()).toBe(404);
  await expect(page.getByRole("heading", { name: "Page not found" })).toBeVisible();
});

for (const theme of ["light", "dark"] as const) {
  test(`has no accessibility violations in the ${theme} theme`, async ({ page }) => {
    await page.emulateMedia({ colorScheme: theme });
    for (const route of [
      "/",
      "/quickstart/",
      "/guides/custom-adapters/",
      "/reference/compatibility/",
      "/reference/api/",
    ]) {
      await page.goto(route);
      await expect(
        page.getByRole("button", { name: "Copy code" }).or(page.locator("h1")).first(),
      ).toBeVisible();
      const { violations } = await new AxeBuilder({ page }).analyze();
      expect(violations.map((v) => `${route} ${v.id}: ${v.nodes[0]?.html}`)).toEqual([]);
    }
  });
}

test("search opens with the keyboard and leads to a page", async ({ page }) => {
  await open(page, "/");
  const dialog = page.getByRole("dialog", { name: "Search documentation" });
  // React adds the key listener shortly after the island counts as ready.
  await expect(async () => {
    if (!(await dialog.isVisible())) await page.keyboard.press("Control+k");
    await expect(dialog).toBeVisible({ timeout: 500 });
  }).toPass({ timeout: 5000 });
  await page.keyboard.type("percentile");
  await expect(dialog.getByRole("option").first()).toBeVisible();
  await expect(dialog.getByRole("option", { name: /calibration/i }).first()).toBeVisible();
  const { violations } = await new AxeBuilder({ page }).include("[role=dialog]").analyze();
  expect(violations.map((v) => `${v.id}: ${v.nodes[0]?.html}`)).toEqual([]);
  await page.keyboard.press("Enter");
  await expect(page).not.toHaveURL("/");
  await expect(page.locator("h1")).toBeVisible();
});

test("search reports when nothing matches and closes with Escape", async ({ page }) => {
  await open(page, "/");
  await page.getByRole("button", { name: "Search" }).click();
  const dialog = page.getByRole("dialog");
  await page.keyboard.type("zzqxv");
  await expect(dialog.getByRole("status")).toContainText("No results");
  await page.keyboard.press("Escape");
  await expect(dialog).toBeHidden();
});

test("theme choice is applied, stored and follows the system again", async ({ page }) => {
  await page.emulateMedia({ colorScheme: "light" });
  await open(page, "/");
  const html = page.locator("html");
  await expect(html).not.toHaveClass(/dark/);
  await page.getByRole("button", { name: "Dark theme" }).click();
  await expect(html).toHaveClass(/dark/);
  await open(page, "/installation/");
  await expect(html).toHaveClass(/dark/);
  await expect(page.getByRole("button", { name: "Dark theme" })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await page.getByRole("button", { name: "System theme" }).click();
  await expect(html).not.toHaveClass(/dark/);
  await page.emulateMedia({ colorScheme: "dark" });
  await expect(html).toHaveClass(/dark/);
});

test("navigation reaches another page", async ({ page, isMobile }) => {
  await open(page, "/");
  if (isMobile) {
    await expect(page.locator("aside").first()).toBeHidden();
    await page.getByRole("button", { name: "Open navigation" }).click();
    await expect(page.getByRole("dialog", { name: "Documentation" })).toBeVisible();
  }
  const navigation = page.getByRole("navigation", { name: "Documentation" });
  await expect(navigation.getByRole("link", { name: "Kaiwen Quantization" })).toHaveAttribute(
    "aria-current",
    "page",
  );
  await navigation.getByRole("link", { name: "Calibration" }).click();
  await expect(page).toHaveURL("/guides/calibration/");
  await expect(page.locator("h1")).toHaveText("Calibration");
});

test("code can be copied", async ({ page, context }) => {
  await context.grantPermissions(["clipboard-read", "clipboard-write"]);
  await open(page, "/installation/");
  await page.getByRole("button", { name: "Copy code" }).first().click();
  await expect(page.getByRole("button", { name: "Copied" })).toBeVisible();
  const text = await page.evaluate(() => navigator.clipboard.readText());
  expect(text).toMatch(/^pip install "kaiwen-quantization\[onnx\]/);
});

test("table of contents links to headings", async ({ page, isMobile }) => {
  test.skip(isMobile, "shown on wide screens only");
  await open(page, "/guides/evaluation/");
  const toc = page.getByRole("navigation", { name: "On this page" });
  await toc.getByRole("link", { name: "In automation" }).click();
  await expect(page).toHaveURL(/#in-automation$/);
  await expect(page.getByRole("heading", { name: "In automation" })).toBeInViewport();
});

test("the header fits a narrow phone", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 640 });
  await open(page, "/");
  const width = await page.evaluate(() => document.documentElement.scrollWidth);
  expect(width).toBeLessThanOrEqual(320);
  await expect(
    page.locator("header").getByRole("link", { name: "Kaiwen Quantization" }),
  ).toBeVisible();
});

test("the overview links to the package on PyPI", async ({ page }) => {
  await page.goto("/");
  const link = page.getByRole("main").getByRole("link", { name: /^PyPI \d+\.\d+\.\d+$/ });
  await expect(link).toHaveAttribute("href", "https://pypi.org/project/kaiwen-quantization/");
});
