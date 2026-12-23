import { dispW, fmtPlain } from './lib.js'

// Standard adult bands, the same at the CDC and WHO. `from` is the lowest BMI in the band.
export const BANDS = [
  { title: 'Underweight', short: 'Underweight', from: 0 },
  { title: 'Healthy weight', short: 'Healthy', from: 18.5 },
  { title: 'Overweight', short: 'Overweight', from: 25 },
  { title: 'Obesity', short: 'Obesity', from: 30 },
]
const HEALTHY = BANDS[1].from
const OVER = BANDS[2].from
export const SCALE = [12, 40]

// Rounded before it is put in a band, so the number shown and its band can never disagree.
export function bmi(kg, cm) {
  return kg > 0 && cm > 0 ? Math.round((kg / (cm / 100) ** 2) * 10) / 10 : null
}

export const bandOf = value => BANDS.findLast(b => value >= b.from)

// Place on the drawn scale from 0 to 1. Values past either end stay at that end.
export function scalePos(value) {
  const [lo, hi] = SCALE
  return (Math.min(hi, Math.max(lo, value)) - lo) / (hi - lo)
}

// Lowest and highest weight that read as healthy, in tenths of the user's unit.
export function healthyRange(cm, unit) {
  const tenths = cutoff => dispW((cutoff - 0.05) * (cm / 100) ** 2, unit) * 10
  return [Math.ceil(tenths(HEALTHY)) / 10, (Math.ceil(tenths(OVER)) - 1) / 10]
}

// Distance from the healthy range in the user's unit: positive above it, negative below, 0 inside.
export function offRange(kg, cm, unit) {
  const value = bmi(kg, cm)
  const [low, high] = healthyRange(cm, unit)
  const tenths = limit => Math.round((dispW(kg, unit) - limit) * 10) / 10
  if (value >= OVER) return Math.max(0.1, tenths(high))
  if (value < HEALTHY) return Math.min(-0.1, tenths(low))
  return 0
}

// Height is stored in centimetres. Imperial shows feet and inches, to the nearest half inch.

export const HEIGHT_CM = [100, 250]
export const heightLimits = unit => (unit === 'imperial' ? '3 ft 4 in and 8 ft 2 in' : '100 and 250 cm')
const CM_PER_IN = 2.54
const isHeight = cm => cm >= HEIGHT_CM[0] && cm <= HEIGHT_CM[1]

export const dispH = (cm, unit) => (unit === 'imperial' ? cm / CM_PER_IN : cm)
export const storeH = (value, unit) => Math.round(value * (unit === 'imperial' ? CM_PER_IN : 1) * 100) / 100

export function savedHeight(settings) {
  const cm = Number(settings.heightCm)
  return isHeight(cm) ? cm : 0
}

// The text for each height box: [cm] or [feet, inches].
export function heightFields(cm, unit) {
  if (unit !== 'imperial') return [cm ? fmtPlain(cm, 1) : '']
  if (!cm) return ['', '']
  const inches = Math.round(dispH(cm, unit) * 2) / 2
  return [String(Math.floor(inches / 12)), fmtPlain(inches % 12, 1)]
}

// Reads the boxes back: centimetres, 0 when they are empty, null when it cannot be a height.
export function readHeight(fields, unit) {
  const typed = fields.map(text => text.trim().replace(',', '.'))
  const [a, b = 0] = typed.map(Number)
  if (a === 0 && b === 0) return 0
  const metres = unit !== 'imperial' && /^[12]\.\d/.test(typed[0])
  const cm = storeH(unit === 'imperial' ? a * 12 + b : metres ? a * 100 : a, unit)
  return isHeight(cm) ? cm : null
}

export function heightLabel(cm, unit) {
  const [a, b] = heightFields(cm, unit)
  return unit === 'imperial' ? `${a} ft ${b} in` : `${a} cm`
}
