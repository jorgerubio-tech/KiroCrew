import { describe, expect, it } from 'vitest'
import { store } from './index'
import { setActiveSlot } from './chatSlice'

describe('the shared store between tests', () => {
  it('a test opens a session', () => {
    store.dispatch(setActiveSlot('slot-left-open'))
    expect(store.getState().chat.activeSlot).toBe('slot-left-open')
  })

  it('the next test in the file starts from the initial state', () => {
    expect(store.getState().chat.activeSlot).not.toBe('slot-left-open')
  })
})
