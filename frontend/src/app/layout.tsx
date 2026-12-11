import type { Metadata } from "next";
import "./globals.css";
export const metadata: Metadata = { title: "BioVision AI | Image intelligence workspace", description: "Private AI-assisted image review with evidence trails for plant, human and animal images." };
export default function RootLayout({children}:{children:React.ReactNode}) { return <html lang="en"><body>{children}</body></html>; }
