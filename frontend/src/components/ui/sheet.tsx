import * as DialogPrimitive from "@radix-ui/react-dialog";
import { X } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import type { ReactNode } from "react";
import { cn } from "../../lib/utils";

export interface SheetProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  title: string;
  description?: string;
  side?: "left" | "right";
  className?: string;
  children: ReactNode;
}

export function Sheet({
  children,
  className,
  description,
  onOpenChange,
  open,
  side = "right",
  title
}: SheetProps) {
  const slideOffset = side === "left" ? -32 : 32;

  return (
    <DialogPrimitive.Root onOpenChange={onOpenChange} open={open}>
      <AnimatePresence>
        {open ? (
          <DialogPrimitive.Portal forceMount>
            <DialogPrimitive.Overlay asChild forceMount>
              <motion.div
                animate={{ opacity: 1 }}
                className="fixed inset-0 z-50 bg-black/35 backdrop-blur-[2px]"
                exit={{ opacity: 0 }}
                initial={{ opacity: 0 }}
                transition={{ duration: 0.18, ease: "easeOut" }}
              />
            </DialogPrimitive.Overlay>
            <DialogPrimitive.Content asChild forceMount>
              <motion.div
                animate={{ opacity: 1, x: 0 }}
                className={cn(
                  "fixed inset-y-0 z-50 flex w-full max-w-[460px] flex-col border-border bg-background shadow-2xl outline-hidden",
                  side === "left" ? "left-0 border-r" : "right-0 border-l",
                  className
                )}
                exit={{ opacity: 0, x: slideOffset }}
                initial={{ opacity: 0, x: slideOffset }}
                transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
              >
                <div className="flex items-start justify-between gap-4 border-b border-border px-5 py-4">
                  <div className="min-w-0">
                    <DialogPrimitive.Title className="text-base font-semibold tracking-tight text-foreground">
                      {title}
                    </DialogPrimitive.Title>
                    {description ? (
                      <DialogPrimitive.Description className="mt-1 text-xs leading-relaxed text-muted-foreground">
                        {description}
                      </DialogPrimitive.Description>
                    ) : null}
                  </div>
                  <DialogPrimitive.Close
                    aria-label="关闭面板"
                    className="inline-flex size-8 shrink-0 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-muted hover:text-foreground focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring/40"
                  >
                    <X className="size-4" strokeWidth={1.75} aria-hidden />
                  </DialogPrimitive.Close>
                </div>
                <div className="flex-1 overflow-y-auto px-5 py-4">{children}</div>
              </motion.div>
            </DialogPrimitive.Content>
          </DialogPrimitive.Portal>
        ) : null}
      </AnimatePresence>
    </DialogPrimitive.Root>
  );
}
