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
  metadataBase: new URL("https://sutradb-cloud.vercel.app"),
  title: {
    default: "SutraDB Cloud — Hybrid Vector + BM25 Search at 32× Less RAM",
    template: "%s · SutraDB Cloud",
  },
  description:
    "Managed Rust hybrid vector + BM25 database with 0.18ms RoaringBitmap filtering, Time-Decay RRF, 32× BQ-HNSW compression, and Cloudflare R2 durability.",
  openGraph: {
    title: "SutraDB Cloud — Hybrid Vector + BM25 Search at 32× Less RAM",
    description:
      "Provision an isolated namespace in seconds. Sub-millisecond filtered hybrid search backed by Rust SIMD and Cloudflare R2 WAL durability.",
    url: "https://sutradb-cloud.vercel.app",
    siteName: "SutraDB Cloud",
    type: "website",
  },
  twitter: {
    card: "summary_large_image",
    title: "SutraDB Cloud — Hybrid Vector + BM25 Search at 32× Less RAM",
    description:
      "0.18ms 1%-filtered hybrid retrieval, Time-Decay RRF, and Cloudflare R2 durability.",
  },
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
