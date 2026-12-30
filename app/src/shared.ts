// The types that the window and the background process both use.

/** What the Python program says about the dive. See Session.state in live/browser.py. */
export interface DiveState {
  phase: 'ready' | 'connecting' | 'running' | 'done' | 'error'
  message: string
  age: number // seconds since the last picture
  finds: number[] // when each sighting was, in seconds
  // These are missing until the first picture arrives.
  number?: number
  seconds?: number
  status?: string
  people?: number
  view?: 'usable' | 'poor'
  reason?: string
  progress?: number | null // null for a live camera, which has no known length
}

/** Everything the window may ask for. It has no other way to reach the computer. */
export interface Bridge {
  state: () => Promise<DiveState>
  // These three return a message to show if it went wrong, or null if it worked.
  startCamera: (source: string) => Promise<string | null>
  stop: () => Promise<string | null>
  openFolder: () => Promise<string | null>
  // 'cancelled' when the user closed the file window without choosing.
  chooseVideo: () => Promise<string | null>
}

export const CANCELLED = 'cancelled'
