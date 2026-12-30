import type { Bridge } from '../../shared'

declare global {
  interface Window {
    hydro: Bridge
  }
}
