/**
 * Module Purpose:
 *   Root Next.js App Router layout configuring typography, SEO metadata,
 *   custom SVG favicon, and the Warm Paper + Deep Ink editorial surface.
 *
 * Layer:
 *   Frontend App Router — Root Layout (UI Enhancement Pass 1)
 */

import type { Metadata, Viewport } from "next";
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
  title: "Spend It Right — Creator Campaign Budget Co-Pilot",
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

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  themeColor: "#F7F7F5",
};

/** Root layout wrapping every route in the Spend It Right frontend. */
export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body
        className={`${geistSans.variable} ${geistMono.variable} min-h-screen bg-[#F7F7F5] text-[#141413] antialiased selection:bg-teal-100 selection:text-[#141413]`}
      >
        {children}
      </body>
    </html>
  );
}
