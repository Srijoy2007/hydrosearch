import type { ComponentProps } from 'react'

const SHAPE =
  'min-h-11 cursor-pointer rounded-full border border-line px-5 font-semibold ' +
  'hover:border-soft focus-visible:outline-3 focus-visible:outline-offset-2 ' +
  'focus-visible:outline-aqua disabled:cursor-default disabled:opacity-50'

/** main marks the one thing the user most likely wants to press. */
export function Button({ main = false, ...rest }: ComponentProps<'button'> & { main?: boolean }) {
  return (
    <button
      type="button"
      className={`${SHAPE} ${main ? 'bg-white text-black' : 'bg-raise'}`}
      {...rest}
    />
  )
}
