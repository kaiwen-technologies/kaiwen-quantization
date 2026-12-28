import { MenuIcon } from "lucide-react";

import { NavList } from "@/components/nav-list";
import { Button } from "@/components/ui/button";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
  SheetTrigger,
} from "@/components/ui/sheet";
import type { NavSection } from "@/lib/navigation";

export function MobileNav({ sections, current }: { sections: NavSection[]; current: string }) {
  return (
    <Sheet>
      <SheetTrigger asChild>
        <Button variant="ghost" size="icon" aria-label="Open navigation">
          <MenuIcon />
        </Button>
      </SheetTrigger>
      <SheetContent side="left" className="overflow-y-auto">
        <SheetHeader>
          <SheetTitle>Documentation</SheetTitle>
          <SheetDescription className="sr-only">All pages</SheetDescription>
        </SheetHeader>
        <nav aria-label="Documentation" className="px-3 pb-8">
          <NavList sections={sections} current={current} />
        </nav>
      </SheetContent>
    </Sheet>
  );
}
