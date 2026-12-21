import * as CollapsiblePrimitive from "@radix-ui/react-collapsible";
import { ChevronRight } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import type { ReactNode } from "react";
import { cn } from "../../lib/utils";

export interface DisclosureProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  icon?: ReactNode;
  title: ReactNode;
  badge?: ReactNode;
  className?: string;
  children: ReactNode;
}

export function Disclosure({
  badge,
  children,
  className,
  icon,
  onOpenChange,
  open,
  title
}: DisclosureProps) {
  return (
    <CollapsiblePrimitive.Root
      className={cn("overflow-hidden rounded-lg border border-border bg-surface/65", className)}
      onOpenChange={onOpenChange}
      open={open}
    >
      <CollapsiblePrimitive.Trigger className="flex w-full items-center justify-between gap-2 px-3 py-2 text-left text-xs font-medium text-foreground transition-colors hover:bg-muted/60 focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring/40">
        <span className="flex min-w-0 items-center gap-2">
          <ChevronRight
            className={cn(
              "size-3.5 shrink-0 text-muted-foreground transition-transform duration-150",
              open && "rotate-90 text-foreground"
            )}
            strokeWidth={1.75}
            aria-hidden
          />
          {icon}
          <span className="truncate">{title}</span>
        </span>
        {badge !== undefined && badge !== null ? (
          <span className="shrink-0 font-mono text-[11px] text-muted-foreground tabular-nums">
            {badge}
          </span>
        ) : null}
      </CollapsiblePrimitive.Trigger>
      <AnimatePresence initial={false}>
        {open ? (
          <CollapsiblePrimitive.Content asChild forceMount>
            <motion.div
              animate={{ height: "auto", opacity: 1 }}
              className="overflow-hidden border-t border-border/80 bg-background/80"
              exit={{ height: 0, opacity: 0 }}
              initial={{ height: 0, opacity: 0 }}
              transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
            >
              <div className="p-3">{children}</div>
            </motion.div>
          </CollapsiblePrimitive.Content>
        ) : null}
      </AnimatePresence>
    </CollapsiblePrimitive.Root>
  );
}
