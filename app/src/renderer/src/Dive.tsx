import type { DiveState } from '../../shared'
import { Button } from './Button'
import { clock, isBusy, isFrozen } from './status'

interface Props {
  dive: DiveState
  lost: boolean
  name: number // different for every dive, so an old dive's picture is never shown again
  onAnother: () => void
}

/** The dive itself: the newest picture, a few facts, and Stop. */
export function Dive({ dive, lost, name, onAnother }: Props) {
  const old = lost || isFrozen(dive)
  const facts = [
    ['Time', dive.seconds === undefined ? '-' : clock(dive.seconds)],
    ['View', dive.view ?? '-'],
    ['Boxes now', dive.people ?? '-'],
    ['Sightings', dive.finds.length]
  ]
  return (
    <>
      {dive.message && (
        <p role="status" className="rounded-3xl border border-line bg-panel px-5 py-3">
          {dive.message}
        </p>
      )}
      <section className="min-h-0 flex-1 overflow-hidden rounded-3xl border border-line bg-black">
        {dive.number !== undefined && (
          <img
            src={`hydro://engine/picture/boxes?${name}-${dive.number}`}
            alt="Camera picture with a red box around each possible person"
            className={`size-full object-contain ${old ? 'opacity-35' : ''}`}
          />
        )}
      </section>
      <section className="flex flex-wrap items-center gap-x-10 gap-y-3 rounded-3xl border border-line bg-panel px-5 py-4">
        <dl className="flex flex-wrap gap-x-10 gap-y-2">
          {facts.map(([label, value]) => (
            <div key={label}>
              <dt className="text-sm text-soft">{label}</dt>
              <dd className="font-mono">{value}</dd>
            </div>
          ))}
        </dl>
        <div className="ml-auto">
          {isBusy(dive) ? (
            <Button onClick={() => void window.hydro.stop()}>Stop</Button>
          ) : (
            <Button main onClick={onAnother}>
              Start another
            </Button>
          )}
        </div>
      </section>
    </>
  )
}
