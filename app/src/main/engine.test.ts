import { join } from 'node:path'
import { expect, test } from 'vitest'
import { Engine, findAddress, pythonPath } from './engine'

test('finds the address in what Python prints', () => {
  const printed = '\nHydroSearch is running. If no page opened, go to http://127.0.0.1:8766\nKeep'
  expect(findAddress(printed)).toBe('http://127.0.0.1:8766')
  expect(findAddress('loading the model')).toBeNull()
})

test('Python sits in a different place on Windows', () => {
  expect(pythonPath('p', 'linux')).toBe(join('p', '.venv', 'bin', 'python'))
  expect(pythonPath('p', 'win32')).toBe(join('p', '.venv', 'Scripts', 'python.exe'))
})

test('a missing Python is reported, not waited for', async () => {
  await expect(new Engine().start('no-such-folder')).rejects.toThrow()
})
