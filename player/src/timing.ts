/** Chart time (0 = first measure) → seconds in the audio file: the first measure is at -OFFSET. */
export function chartToMedia(chartSec: number, offsetSec: number): number {
  return chartSec - offsetSec;
}

export function mediaToChart(mediaSec: number, offsetSec: number): number {
  return mediaSec + offsetSec;
}
