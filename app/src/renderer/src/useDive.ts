import { useEffect, useState } from 'react'
import type { DiveState } from '../../shared'

const ASK_EVERY = 100 // milliseconds. Python handles about 10 pictures a second

/** The newest news about the dive, and whether Python has stopped answering. */
export function useDive(): { dive: DiveState | null; lost: boolean } {
  const [dive, setDive] = useState<DiveState | null>(null)
  const [lost, setLost] = useState(false)

  useEffect(() => {
    let active = true
    let timer: ReturnType<typeof setTimeout>
    async function ask(): Promise<void> {
      try {
        const news = await window.hydro.state()
        if (active) {
          setDive(news)
          setLost(false)
        }
      } catch {
        if (active) setLost(true)
      }
      if (active) timer = setTimeout(ask, ASK_EVERY) // ask again only after an answer
    }
    void ask()
    return () => {
      active = false
      clearTimeout(timer)
    }
  }, [])

  return { dive, lost }
}
