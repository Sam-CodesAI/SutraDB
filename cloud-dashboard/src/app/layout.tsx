import type { Metadata } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import "./globals.css";

const inter = Inter({
  variable: "--font-inter",
  subsets: ["latin"],
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  variable: "--font-jetbrains-mono",
  subsets: ["latin"],
  display: "swap",
});

export const metadata: Metadata = {
  title: "SutraDB Cloud — Managed Hybrid Vector Engine",
  description:
    "Deploy isolated hybrid vector namespaces powered by BQ-HNSW 32x RAM compression, 0.18ms Roaring-filtered search, Time-Decay RRF, and Cloudflare R2 durability.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      className={`${inter.variable} ${jetbrainsMono.variable} dark h-full antialiased`}
    >
      <body className="min-h-full bg-[#09090B] text-[#FAFAFA] font-sans flex flex-col selection:bg-[#F59E0B]/30 selection:text-[#FAFAFA]">
        {children}
      </body>
    </html>
  );
}
