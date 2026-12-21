import { GripVertical } from "lucide-react";
import type { ComponentProps } from "react";
import { Panel, PanelGroup, PanelResizeHandle } from "react-resizable-panels";
import { cn } from "../../lib/utils";

export function ResizablePanelGroup({
  className,
  ...props
}: ComponentProps<typeof PanelGroup>) {
  return (
    <PanelGroup
      className={cn("flex h-full w-full data-[panel-group-direction=vertical]:flex-col", className)}
      {...props}
    />
  );
}

export const ResizablePanel = Panel;

export interface ResizableHandleProps extends ComponentProps<typeof PanelResizeHandle> {
  withHandle?: boolean;
}

export function ResizableHandle({
  className,
  withHandle = true,
  ...props
}: ResizableHandleProps) {
  return (
    <PanelResizeHandle
      className={cn(
        "group relative flex w-px items-center justify-center bg-border transition-colors hover:bg-accent/60 focus-visible:outline-hidden focus-visible:ring-1 focus-visible:ring-ring data-[resize-handle-state=drag]:bg-accent after:absolute after:inset-y-0 after:left-1/2 after:w-2.5 after:-translate-x-1/2",
        className
      )}
      {...props}
    >
      {withHandle ? (
        <div className="z-10 flex h-7 w-3.5 items-center justify-center rounded-sm border border-border bg-background text-muted-foreground opacity-0 shadow-2xs transition-opacity group-hover:opacity-100 group-data-[resize-handle-state=drag]:opacity-100">
          <GripVertical className="size-2.5" strokeWidth={2} aria-hidden />
        </div>
      ) : null}
    </PanelResizeHandle>
  );
}
