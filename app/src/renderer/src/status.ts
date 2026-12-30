// Decides what the big status bar says. Kept apart from the screen so it can be tested.
import type { DiveState } from '../../shared'

const OLD_AFTER = 2 // seconds without a new picture before we call it frozen

export interface Status {
  headline: string
  detail: string
  kind: 'calm' | 'person' | 'careful'
}

export const isBusy = (dive: DiveState) => dive.phase === 'connecting' || dive.phase === 'running'

export const isFrozen = (dive: DiveState) => dive.phase === 'running' && dive.age > OLD_AFTER

export function clock(seconds: number): string {
  const whole = Math.floor(seconds)
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`
}

/** lost means Python has stopped answering, so anything on screen is old. */
export function readStatus(dive: DiveState, lost: boolean): Status {
  if (lost) {
    const detail = 'This picture is old. Close HydroSearch and open it again.'
    return { headline: 'NOT RUNNING', detail, kind: 'careful' }
  }
  if (isFrozen(dive)) {
    const detail = `Last picture ${Math.round(dive.age)} seconds ago.`
    return { headline: 'PICTURE FROZEN', detail, kind: 'careful' }
  }
  if (!isBusy(dive)) {
    const seen = dive.number !== undefined
    const headline = seen ? 'Stopped' : 'No picture'
    const detail = seen ? 'The last picture is not live.' : ''
    return { headline, detail, kind: dive.phase === 'error' ? 'careful' : 'calm' }
  }
  if (!dive.status) return { headline: 'Waiting for the first picture', detail: '', kind: 'calm' }
  if (dive.people) {
    const boxes = dive.people === 1 ? '1 box.' : `${dive.people} boxes.`
    const detail = `${boxes} There may be more people than the boxes show.`
    return { headline: dive.status, detail, kind: 'person' }
  }
  // Python's own words, which always include "people may be missed".
  if (dive.view === 'poor') {
    return { headline: dive.status, detail: `Poor view: ${dive.reason}.`, kind: 'careful' }
  }
  return { headline: dive.status, detail: '', kind: 'calm' }
}
