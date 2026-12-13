/**
 * Typed convenience wrappers around `@vitavision/ui`'s `toast`.
 */

import { toast } from "@vitavision/ui";

export function notifySuccess(title: string, description?: string): string {
  return toast(
    description === undefined
      ? { tone: "success", title }
      : { tone: "success", title, description },
  );
}

export function notifyError(title: string, description?: string): string {
  return toast(
    description === undefined
      ? { tone: "error", title }
      : { tone: "error", title, description },
  );
}

export function notifyInfo(title: string, description?: string): string {
  return toast(
    description === undefined
      ? { tone: "info", title }
      : { tone: "info", title, description },
  );
}
