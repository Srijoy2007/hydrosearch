import { useState } from 'react'
import { Button } from './Button'
import { Choose } from './Choose'
import { Dive } from './Dive'
import { isBusy, readStatus } from './status'
import { useDive } from './useDive'

const COLOURS = {
  calm: 'bg-raise',
  person: 'bg-person text-black',
  careful: 'bg-careful text-black'
}
const READY = { headline: 'Ready', detail: 'Choose a camera or a video.', kind: 'calm' } as const

export function App() {
  const { dive, lost } = useDive()
  const [started, setStarted] = useState<number | null>(null) // when this dive began, or none

  if (!dive) return null // the first answer takes a moment
  const diving = started !== null || isBusy(dive)
  const status = diving || lost ? readStatus(dive, lost) : READY

  return (
    <main className="flex h-dvh flex-col gap-3 p-4">
      <header className="flex items-center gap-4 rounded-3xl border border-line bg-panel px-4 py-3">
        <h1 className="text-lg font-semibold">HydroSearch</h1>
        <div
          role="status"
          className={`flex flex-1 flex-wrap items-baseline gap-x-4 rounded-2xl px-5 py-2 ${COLOURS[status.kind]}`}
        >
          <strong className="text-2xl">{status.headline}</strong>
          <span>{status.detail}</span>
        </div>
        <Button onClick={() => void window.hydro.openFolder()}>Saved files</Button>
      </header>
      {diving ? (
        <Dive dive={dive} lost={lost} name={started ?? 0} onAnother={() => setStarted(null)} />
      ) : (
        <Choose onStarted={() => setStarted(Date.now())} />
      )}
      <p className="px-2 text-sm text-soft">
        <strong>Test version, not a safety device.</strong> It misses many people, even in clear
        water. Never rely on it to watch swimmers. Pictures stay on this computer.
      </p>
    </main>
  )
}
