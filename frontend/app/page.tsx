import { Analyzer } from "@/components/Analyzer";

export default function Home() {
  return (
    <main className="mx-auto w-full max-w-3xl flex-1 px-4 py-10 sm:py-14">
      <header className="mb-8">
        <h1 className="text-3xl font-bold tracking-tight text-zinc-900 sm:text-4xl">HireGuard</h1>
        <p className="mt-2 text-zinc-700">
          Got a job offer that feels too good to be true? Paste it here. HireGuard checks it for
          known scam patterns and tells you whether it looks safe, suspicious or like a scam.
        </p>
      </header>

      <Analyzer />

      <footer className="mt-12 border-t border-zinc-200 pt-4 text-xs text-zinc-500">
        <p>
          HireGuard gives a second opinion, not a guarantee. Never pay a fee to get a job, and
          never share OTPs, bank details or ID documents before you have verified the employer.
          Email addresses and phone numbers are removed before anything is stored.
        </p>
      </footer>
    </main>
  );
}
