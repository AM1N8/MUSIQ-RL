/** VU meter for the reward the agent is collecting. */
export function Meter({ value, label }: { value: number; label: string }) {
  const at = (v: number) => -48 + ((v + 1) / 2) * 96
  const point = (v: number, r: number) => {
    const a = ((at(v) - 90) * Math.PI) / 180
    return `${(80 + Math.cos(a) * r).toFixed(1)} ${(92 + Math.sin(a) * r).toFixed(1)}`
  }
  return (
    <div className="meter" role="img" aria-label={`${label}: ${value.toFixed(1)} on a scale from -1 to 1`}>
      <svg viewBox="0 0 160 92">
        <path className="meter-arc" d={`M${point(-1, 68)}A68 68 0 0 1 ${point(0, 68)}`} />
        <path className="meter-arc is-good" d={`M${point(0, 68)}A68 68 0 0 1 ${point(1, 68)}`} />
        {[-1, -0.5, 0, 0.5, 1].map((v) => (
          <g key={v}>
            <path className="meter-tick" d={`M${point(v, 68)}L${point(v, 74)}`} />
            <text className="meter-number" x={point(v, 82).split(' ')[0]} y={point(v, 82).split(' ')[1]}>
              {v === 0 ? '0' : v > 0 ? `+${v}` : `−${-v}`}
            </text>
          </g>
        ))}
        <g className="meter-needle" style={{ transform: `rotate(${at(value)}deg)` }}>
          <path d="M80 92L80 28" />
        </g>
      </svg>
      <span>{label}</span>
    </div>
  )
}
