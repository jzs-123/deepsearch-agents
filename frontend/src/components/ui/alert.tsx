import { cva, type VariantProps } from "class-variance-authority";
import { AlertCircle, AlertTriangle, CheckCircle2, Info } from "lucide-react";
import type { HTMLAttributes, ReactNode } from "react";
import { cn } from "../../lib/utils";

const alertVariants = cva(
  "relative flex items-start gap-2.5 rounded-lg border px-3.5 py-3 text-sm",
  {
    variants: {
      variant: {
        default: "border-border bg-surface text-foreground",
        info: "border-accent/25 bg-accent-soft text-foreground",
        success: "border-success/30 bg-success-soft text-foreground",
        warning: "border-warning/35 bg-warning-soft text-foreground",
        destructive: "border-destructive/30 bg-destructive-soft text-destructive"
      }
    },
    defaultVariants: {
      variant: "default"
    }
  }
);

export interface AlertProps
  extends Omit<HTMLAttributes<HTMLDivElement>, "title">,
    VariantProps<typeof alertVariants> {
  title?: ReactNode;
  description?: ReactNode;
}

export function Alert({
  children,
  className,
  description,
  title,
  variant = "default",
  ...props
}: AlertProps) {
  let icon: ReactNode = <Info className="mt-0.5 size-4 shrink-0 text-accent" aria-hidden />;
  if (variant === "success") {
    icon = <CheckCircle2 className="mt-0.5 size-4 shrink-0 text-success" aria-hidden />;
  } else if (variant === "warning") {
    icon = <AlertTriangle className="mt-0.5 size-4 shrink-0 text-warning" aria-hidden />;
  } else if (variant === "destructive") {
    icon = <AlertCircle className="mt-0.5 size-4 shrink-0 text-destructive" aria-hidden />;
  }

  return (
    <div className={cn(alertVariants({ variant }), className)} role="alert" {...props}>
      {icon}
      <div className="min-w-0 flex-1 space-y-1">
        {title ? <div className="font-medium leading-snug">{title}</div> : null}
        {description ? <div className="text-xs leading-relaxed text-muted-foreground">{description}</div> : null}
        {children}
      </div>
    </div>
  );
}
