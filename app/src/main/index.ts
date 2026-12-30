// The background process: it owns the window and the Python program.
import { join } from 'node:path'
import { app, BrowserWindow, dialog, ipcMain, protocol } from 'electron'
import { CANCELLED } from '../shared'
import { Engine } from './engine'

const VIDEO_TYPES = ['mp4', 'mov', 'm4v', 'avi', 'mkv', 'webm', '3gp'] // same as live/browser.py
const engine = new Engine()

// Pictures reach the window as hydro://engine/picture/... This must be said before the app is ready.
protocol.registerSchemesAsPrivileged([
  { scheme: 'hydro', privileges: { standard: true, secure: true } }
])

function answerTheWindow(window: BrowserWindow): void {
  protocol.handle('hydro', (request) => {
    const { pathname } = new URL(request.url)
    const isPicture = /^\/(picture|find)\/\w+$/.test(pathname)
    return isPicture ? engine.get(pathname) : new Response(null, { status: 404 })
  })
  ipcMain.handle('state', () => engine.state())
  ipcMain.handle('start-camera', (_, source: string) => engine.send('/camera', String(source)))
  ipcMain.handle('stop', () => engine.send('/stop'))
  ipcMain.handle('open-folder', () => engine.send('/folder'))
  ipcMain.handle('choose-video', async () => {
    const { filePaths } = await dialog.showOpenDialog(window, {
      properties: ['openFile'],
      filters: [{ name: 'Videos', extensions: VIDEO_TYPES }]
    })
    return filePaths[0] ? engine.sendVideo(filePaths[0]) : CANCELLED
  })
}

function openWindow(): BrowserWindow {
  const window = new BrowserWindow({
    width: 1440,
    height: 900,
    minWidth: 800,
    minHeight: 600,
    backgroundColor: '#07090b',
    autoHideMenuBar: true,
    webPreferences: { preload: join(__dirname, '../preload/index.js') }
  })
  // This window only ever shows our own screen, never a website.
  window.webContents.setWindowOpenHandler(() => ({ action: 'deny' }))
  window.webContents.on('will-navigate', (event) => event.preventDefault())
  return window
}

async function main(): Promise<void> {
  await app.whenReady()
  try {
    await engine.start(join(app.getAppPath(), '..'))
  } catch (error) {
    dialog.showErrorBox('HydroSearch could not start', (error as Error).message)
    app.quit()
    return
  }
  const window = openWindow()
  answerTheWindow(window)
  const devServer = process.env['ELECTRON_RENDERER_URL'] // set by `npm run dev`
  if (devServer) await window.loadURL(devServer)
  else await window.loadFile(join(__dirname, '../renderer/index.html'))
}

app.on('window-all-closed', () => app.quit())

let closing = false
app.on('will-quit', (event) => {
  if (closing) return
  event.preventDefault() // wait until the dive's files are saved, then quit again
  closing = true
  void engine.stop().finally(() => app.quit())
})

if (app.requestSingleInstanceLock()) void main()
else app.exit() // it is already open, and two copies would fight over the camera
