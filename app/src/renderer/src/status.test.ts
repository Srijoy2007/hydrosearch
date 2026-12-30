import { expect, test } from 'vitest'
import type { DiveState } from '../../shared'
import { clock, readStatus } from './status'

const running: DiveState = {
  phase: 'running',
  message: '',
  age: 0.1,
  finds: [],
  number: 5,
  seconds: 1,
  status: 'NOTHING SEEN: people may be missed',
  people: 0,
  view: 'usable',
  reason: ''
}

test('nothing seen always comes with its warning', () => {
  expect(readStatus(running, false).headline).toContain('people may be missed')
})

test('only a person makes the bar red, even in a poor view', () => {
  const person: DiveState = { ...running, status: 'PERSON', people: 2, view: 'poor' }
  expect(readStatus(person, false)).toMatchObject({ headline: 'PERSON', kind: 'person' })
  expect(readStatus({ ...running, view: 'poor' }, false).kind).toBe('careful')
  expect(readStatus({ ...running, phase: 'error' }, false).kind).toBe('careful')
})

test('an old picture is never shown as live', () => {
  const person: DiveState = { ...running, status: 'PERSON', people: 1 }
  expect(readStatus({ ...person, age: 3 }, false).headline).toBe('PICTURE FROZEN')
  expect(readStatus(person, true).headline).toBe('NOT RUNNING')
  expect(readStatus({ ...person, phase: 'done' }, false).headline).toBe('Stopped')
})

test('clock', () => {
  expect([clock(0), clock(9.9), clock(167)]).toEqual(['0:00', '0:09', '2:47'])
})
