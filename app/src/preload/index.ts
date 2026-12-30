// The only door between the window and the background process.
import { contextBridge, ipcRenderer } from 'electron'
import type { Bridge } from '../shared'

const bridge: Bridge = {
  state: () => ipcRenderer.invoke('state'),
  startCamera: (source) => ipcRenderer.invoke('start-camera', source),
  stop: () => ipcRenderer.invoke('stop'),
  openFolder: () => ipcRenderer.invoke('open-folder'),
  chooseVideo: () => ipcRenderer.invoke('choose-video')
}

contextBridge.exposeInMainWorld('hydro', bridge)
