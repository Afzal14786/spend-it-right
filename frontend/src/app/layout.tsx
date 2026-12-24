/**
 * Module Purpose:
 *   Root Next.js App Router layout defining typography, SEO metadata, and
 *   base light-mode surface classes for the Spend It Right decision workspace.
 *
 * Layer:
 *   Frontend App Router — Root Layout
 *
 * Inputs & Outputs:
 *   Inputs: Active route children rendered inside <body>.
 *   Outputs: HTML document shell with Geist fonts and Tailwind base styles.
 *
 * Key Design Decisions / Guardrails:
 *   1. Clean High-Contrast Workspace: Uses a calm slate-50 canvas so reach
 *      intervals, conflict alerts, and KPI cards remain instantly scannable.
 */

import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "Spend It Right — AI Creator Campaign Budget Co-Pilot",
  description:
    "Multi-agent ML creator campaign planner combining Trend Scout, calibrated 80% CQR Influencer Intel, Campaign Auditor, and HiGHS MILP budget optimization.",
  icons: {
    icon: [
      {
        url: "/favicon.svg",
        type: "image/svg+xml",
      },
    ],
    shortcut: "/favicon.svg",
  },
};

/** Root layout wrapping every page in the Spend It Right frontend. */
export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body
        className={`${geistSans.variable} ${geistMono.variable} min-h-screen bg-slate-50 text-slate-900 antialiased`}
      >
        {children}
      </body>
    </html>
  );
}
