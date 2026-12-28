import type { NavSection } from "@/lib/navigation";

/** Rendered to static HTML in the sidebar and reused inside the mobile sheet. */
export function NavList({ sections, current }: { sections: NavSection[]; current: string }) {
  return (
    <div className="flex flex-col gap-6">
      {sections.map((section) => (
        <div key={section.title}>
          <p className="px-3 text-sm font-semibold">{section.title}</p>
          <ul className="mt-1">
            {section.items.map((item) => (
              <li key={item.href}>
                <a
                  href={item.href}
                  aria-current={item.href === current ? "page" : undefined}
                  className="text-muted-foreground hover:text-foreground aria-[current=page]:bg-muted aria-[current=page]:text-foreground block rounded-md px-3 py-1.5 text-sm transition-colors aria-[current=page]:font-medium"
                >
                  {item.title}
                </a>
              </li>
            ))}
          </ul>
        </div>
      ))}
    </div>
  );
}
