import { useState } from 'react'
import { CANCELLED } from '../../shared'
import { Button } from './Button'

const PANEL = 'grid content-start gap-4 rounded-3xl border border-line bg-panel p-6'
const FIELD = 'min-h-11 rounded-xl border border-soft bg-deep px-3'

/** The first screen: pick a camera, a phone or a recorded video. */
export function Choose({ onStarted }: { onStarted: () => void }) {
  const [camera, setCamera] = useState('0')
  const [address, setAddress] = useState('')
  const [working, setWorking] = useState(false)
  const [problem, setProblem] = useState('')

  async function begin(start: () => Promise<string | null>): Promise<void> {
    setWorking(true)
    setProblem('')
    try {
      const answer = await start()
      if (answer === null) onStarted()
      else if (answer !== CANCELLED) setProblem(answer)
    } catch {
      setProblem("That didn't work. Try again.")
    }
    setWorking(false)
  }

  return (
    <section className="grid flex-1 content-start gap-3 md:grid-cols-2">
      {problem && (
        <p role="alert" className="rounded-3xl border-2 border-careful bg-panel p-4 md:col-span-2">
          {problem}
        </p>
      )}
      <div className={PANEL}>
        <h2 className="text-lg font-semibold">Phone or webcam, live</h2>
        <p className="text-soft">
          Connect the phone by cable first. If you see the wrong camera, press Stop and try the next
          one.
        </p>
        <div className="flex flex-wrap items-center gap-3">
          <label htmlFor="camera">Camera</label>
          <select
            id="camera"
            className={FIELD}
            value={camera}
            onChange={(event) => setCamera(event.target.value)}
          >
            {['0', '1', '2', '3', '4'].map((n) => (
              <option key={n} value={n}>
                {Number(n) + 1}
              </option>
            ))}
          </select>
          <Button
            main
            disabled={working}
            onClick={() => begin(() => window.hydro.startCamera(camera))}
          >
            Start camera
          </Button>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <label htmlFor="address">Or a phone app's address</label>
          <input
            id="address"
            className={FIELD}
            placeholder="192.168.1.5:8080"
            value={address}
            onChange={(event) => setAddress(event.target.value)}
          />
          <Button
            disabled={working || !address.trim()}
            onClick={() => begin(() => window.hydro.startCamera(address))}
          >
            Connect
          </Button>
        </div>
      </div>
      <div className={PANEL}>
        <h2 className="text-lg font-semibold">A video you recorded</h2>
        <p className="text-soft">
          Use this when the phone was fully underwater. Copy the video to this computer, then choose
          it here.
        </p>
        <div>
          <Button main disabled={working} onClick={() => begin(window.hydro.chooseVideo)}>
            {working ? 'Opening...' : 'Choose a video'}
          </Button>
        </div>
      </div>
    </section>
  )
}
