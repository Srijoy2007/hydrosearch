// Starts the Python program that finds people, talks to it, and closes it safely.
import { type ChildProcess, spawn } from 'node:child_process'
import { createReadStream, statSync } from 'node:fs'
import { request } from 'node:http'
import { basename, join } from 'node:path'
import type { DiveState } from '../shared'

const START_LIMIT = 60_000 // loading the model on a slow computer can take a while
const SAVE_LIMIT = 8_000 // how long a dive may take to finish its files when we close

/** The program prints its address when it is ready. Other lines have none. */
export function findAddress(text: string): string | null {
  return text.match(/http:\/\/127\.0\.0\.1:\d+/)?.[0] ?? null
}

export function pythonPath(project: string, platform = process.platform): string {
  const inside = platform === 'win32' ? ['Scripts', 'python.exe'] : ['bin', 'python']
  return process.env['HYDROSEARCH_PYTHON'] ?? join(project, '.venv', ...inside)
}

export class Engine {
  private child: ChildProcess | null = null
  private address = ''

  /** project is the folder that holds .venv, data and runs. */
  start(project: string): Promise<void> {
    return new Promise((resolve, reject) => {
      const child = spawn(
        pythonPath(project),
        ['-m', 'hydrosearch.live.browser', '--no-open'],
        { cwd: project, windowsHide: true } // so saved dives go in the project's runs folder
      )
      this.child = child
      let printed = ''
      const fail = (why: string) => reject(new Error(`${why}\n\n${printed.slice(-1500)}`))
      const timer = setTimeout(() => fail('It took too long to start.'), START_LIMIT)
      const listen = (part: Buffer) => {
        if (this.address) return // keep reading, or Python stops when the pipe is full
        printed += part.toString()
        const address = findAddress(printed)
        if (address) {
          this.address = address
          clearTimeout(timer)
          resolve()
        }
      }
      child.stdout.on('data', listen)
      child.stderr.on('data', listen)
      child.on('error', (error) => fail(error.message)) // for example, no .venv folder
      child.on('exit', () => {
        clearTimeout(timer)
        this.child = null
        fail('The person finder closed.') // does nothing if it had already started
      })
    })
  }

  get(path: string): Promise<Response> {
    return fetch(this.address + path)
  }

  async state(): Promise<DiveState> {
    return (await this.get('/state')).json() as Promise<DiveState>
  }

  /** Ask Python to do something. Returns a message if it refused, or null. */
  async send(path: string, body = ''): Promise<string | null> {
    const headers = { 'X-HydroSearch': '1' }
    const answer = await fetch(this.address + path, { method: 'POST', body, headers })
    return answer.ok ? null : ((await answer.json()) as { error: string }).error
  }

  /** Copy a video to Python piece by piece, so a long one doesn't fill the memory. */
  sendVideo(file: string): Promise<string | null> {
    return new Promise((resolve, reject) => {
      const address = `${this.address}/video?name=${encodeURIComponent(basename(file))}`
      const headers = { 'X-HydroSearch': '1', 'Content-Length': statSync(file).size }
      const post = request(address, { method: 'POST', headers }, (answer) => {
        let text = ''
        answer.on('data', (part) => (text += part))
        answer.on('end', () => resolve(answer.statusCode === 200 ? null : JSON.parse(text).error))
      })
      post.on('error', reject)
      createReadStream(file).on('error', reject).pipe(post)
    })
  }

  /** Stop the dive, wait for its files to be finished, then close Python. */
  async stop(): Promise<void> {
    const child = this.child
    if (!child) return
    try {
      await this.send('/stop')
      const limit = Date.now() + SAVE_LIMIT
      while (Date.now() < limit) {
        const { phase } = await this.state()
        if (phase !== 'running' && phase !== 'connecting') break
        await new Promise((next) => setTimeout(next, 100))
      }
    } catch {
      // It has already stopped answering, so there is nothing left to wait for.
    }
    child.kill()
  }
}
