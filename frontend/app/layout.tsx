import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Florence-2 Large | Multi-Model Demo Landing Page",
  description:
    "Palantir-inspired landing page with Florence-2 context first, four companion model spotlights, and stacked live demos.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
