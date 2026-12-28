import { FEEDBACK } from '../lib/types'

export const REACTIONS = [
  { key: 'like', label: 'Love it', short: 'Loved', hotkey: 'L' },
  { key: 'full', label: 'Heard it all', short: 'Finished', hotkey: 'F' },
  { key: 'partial', label: 'Heard part', short: 'Heard part', hotkey: 'P' },
  { key: 'skip', label: 'Skip', short: 'Skipped', hotkey: 'S' },
  { key: 'dislike', label: 'Not for me', short: 'Disliked', hotkey: 'D' },
] as const

export const reactionName = (feedback: number) =>
  REACTIONS.find((r) => r.key === FEEDBACK[feedback])?.short ?? ''

const SHAPES = [
  <path key="0" d="M4 4l8 8M12 4l-8 8" />,
  <path key="1" d="M4 3.5v9l6-4.5zM12 3.5v9" />,
  <path key="2" d="M8 2.8a5.2 5.2 0 1 0 0 10.4zM8 2.8a5.2 5.2 0 0 1 0 10.4" />,
  <circle key="3" cx="8" cy="8" r="5.2" />,
  <path key="4" d="M8 13.2C3.6 10 2.4 8 2.4 6.1a2.9 2.9 0 0 1 5.6-1 2.9 2.9 0 0 1 5.6 1c0 1.9-1.2 3.9-5.6 7.1z" />,
]

/** Icon for a reaction. Shape carries the meaning, colour only repeats it. */
export function ReactionMark({ feedback, size = 16 }: { feedback: number; size?: number }) {
  return (
    <svg className={`mark mark-${FEEDBACK[feedback]}`} width={size} height={size} viewBox="0 0 16 16" aria-hidden="true">
      {SHAPES[feedback]}
    </svg>
  )
}
