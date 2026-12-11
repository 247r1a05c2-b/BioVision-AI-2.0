import Link from "next/link";
export default function NotFound(){return <main className="min-h-screen grid place-items-center p-8"><div className="glass rounded-2xl p-10 text-center"><h1 className="text-3xl font-bold">Page not found</h1><p className="muted my-4">The page you requested does not exist.</p><Link className="mint underline" href="/">Return to BioVision</Link></div></main>}
