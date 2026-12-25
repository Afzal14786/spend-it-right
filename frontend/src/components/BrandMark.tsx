/**
 * Module Purpose:
 *   Reusable geometric Spend It Right brand emblem matching public/favicon.svg
 *   so the top navigation uses a clean custom mark instead of generic AI icons.
 *
 * Layer:
 *   Frontend UI Component — Brand Identity (UI Enhancement Pass 1)
 */

export interface BrandMarkProps {
  className?: string;
}

/** Renders the 3-bar Deep Ink & Deep Teal Spend It Right brand mark. */
export function BrandMark({ className = "h-7 w-7" }: BrandMarkProps) {
  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      viewBox="0 0 64 64"
      fill="none"
      aria-hidden="true"
      className={className}
    >
      <rect width="64" height="64" rx="14" fill="#141413" />
      <rect x="14" y="36" width="9" height="14" rx="2.5" fill="#73726C" />
      <rect x="27.5" y="26" width="9" height="24" rx="2.5" fill="#D6D5CE" />
      <rect x="41" y="14" width="9" height="36" rx="2.5" fill="#0F766E" />
      <circle cx="45.5" cy="14" r="3" fill="#2DD4BF" />
    </svg>
  );
}
