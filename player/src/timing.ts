/** Chart time (TJA) → seconds in the audio file. */
export function chartToMedia(chartSec: number, offsetSec: number): number {
  return chartSec - offsetSec;
}

export function mediaToChart(mediaSec: number, offsetSec: number): number {
  return mediaSec + offsetSec;
}
