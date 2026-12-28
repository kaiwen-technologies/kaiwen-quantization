import { SearchIcon } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { Command, CommandInput, CommandItem, CommandList } from "@/components/ui/command";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";

interface Result {
  url: string;
  title: string;
  excerpt: string;
}

interface Pagefind {
  search: (query: string) => Promise<{
    results: {
      data: () => Promise<{
        url: string;
        meta: { title: string };
        excerpt: string;
        sub_results: { title: string; url: string; excerpt: string }[];
      }>;
    }[];
  }>;
}

type Status = "idle" | "loading" | "ready" | "unavailable";

/** The index is written after the Astro build, so it is loaded at run time and never bundled. */
async function loadPagefind(): Promise<Pagefind> {
  const path = "/pagefind/pagefind.js";
  return (await import(/* @vite-ignore */ path)) as Pagefind;
}

/** Pagefind marks matches with <mark> and escapes everything else. Only the text is used here. */
function plain(html: string): string {
  return new DOMParser().parseFromString(html, "text/html").body.textContent ?? "";
}

export function Search() {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<Result[]>([]);
  const [status, setStatus] = useState<Status>("idle");
  const pagefind = useRef<Pagefind | null>(null);

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (event.key.toLowerCase() === "k" && (event.metaKey || event.ctrlKey)) {
        event.preventDefault();
        setOpen((value) => !value);
      }
    }
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, []);

  useEffect(() => {
    let active = true;
    const text = query.trim();
    if (!open || !text) {
      setResults([]);
      setStatus("idle");
      return;
    }
    setStatus("loading");
    async function run() {
      try {
        pagefind.current ??= await loadPagefind();
        const found = await pagefind.current.search(text);
        if (!active) return;
        const pages = await Promise.all(found.results.slice(0, 8).map((item) => item.data()));
        if (!active) return;
        setResults(
          pages.map((page) => {
            const best = page.sub_results[0];
            const heading = best && best.title !== page.meta.title ? `: ${best.title}` : "";
            return {
              url: best?.url ?? page.url,
              title: page.meta.title + heading,
              excerpt: plain(best?.excerpt ?? page.excerpt),
            };
          }),
        );
        setStatus("ready");
      } catch {
        if (active) setStatus("unavailable");
      }
    }
    // Waits for a pause in typing, so that only the final text is searched.
    const timer = setTimeout(() => void run(), 150);
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [query, open]);

  const message = {
    idle: "Type to search the documentation.",
    loading: "Searching…",
    ready: results.length ? "" : `No results for “${query.trim()}”.`,
    unavailable: "Search could not load. Reload the page and try again.",
  }[status];

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>
        <button
          type="button"
          aria-keyshortcuts="Control+K Meta+K"
          className="border-input text-muted-foreground hover:text-foreground flex h-8 cursor-pointer items-center gap-2 rounded-md border px-2 text-sm transition-colors md:w-56"
        >
          <SearchIcon className="size-4 shrink-0" aria-hidden="true" />
          <span className="sr-only md:not-sr-only">Search</span>
          <kbd className="ml-auto hidden font-sans text-xs md:inline">Ctrl K</kbd>
        </button>
      </DialogTrigger>
      <DialogContent
        showCloseButton={false}
        className="top-[12vh] translate-y-0 gap-0 overflow-hidden p-0 sm:max-w-xl"
      >
        <DialogTitle className="sr-only">Search documentation</DialogTitle>
        <DialogDescription className="sr-only">
          Use the arrow keys to move and Enter to open a page.
        </DialogDescription>
        <Command shouldFilter={false} label="Search documentation">
          <CommandInput value={query} onValueChange={setQuery} placeholder="Search" />
          <CommandList className="max-h-[60vh]">
            {results.map((result) => (
              <CommandItem
                key={result.url}
                value={result.url}
                onSelect={() => {
                  setOpen(false);
                  location.assign(result.url);
                }}
                className="flex-col items-start gap-1 px-4 py-3"
              >
                <span className="font-medium">{result.title}</span>
                <span className="text-muted-foreground line-clamp-2">{result.excerpt}</span>
              </CommandItem>
            ))}
          </CommandList>
          <p
            role="status"
            className="text-muted-foreground px-4 py-6 text-center text-sm empty:hidden"
          >
            {message}
          </p>
        </Command>
      </DialogContent>
    </Dialog>
  );
}
