import type { Metadata } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import { ThemeProvider } from "@/components/ThemeProvider";
import { ToastProvider } from "@/components/ToastProvider";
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

const THEME_INIT_SCRIPT = `(function(){try{var t=localStorage.getItem('sutra-theme')||'dark';var r=t==='system'?(window.matchMedia&&window.matchMedia('(prefers-color-scheme: light)').matches?'light':'dark'):t;var h=document.documentElement;if(r==='light'){h.classList.remove('dark');h.classList.add('light');}else{h.classList.remove('light');h.classList.add('dark');}}catch(e){}})();`;

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      suppressHydrationWarning
      className={`${inter.variable} ${jetbrainsMono.variable} dark h-full antialiased`}
    >
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_INIT_SCRIPT }} />
      </head>
      <body className="min-h-full bg-[#09090B] text-[#FAFAFA] font-sans flex flex-col selection:bg-[#F59E0B]/30 selection:text-[#FAFAFA]">
        <ThemeProvider>
          <ToastProvider>{children}</ToastProvider>
        </ThemeProvider>
      </body>
    </html>
  );
}
