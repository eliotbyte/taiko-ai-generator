/** Difficulty icons: sticker style (white edge, dark outline), drawn for this project. */

const INK = "#1d1626";

function star(cx: number, cy: number, R: number, r: number, n: number): string {
  const pts: string[] = [];
  for (let i = 0; i < 2 * n; i++) {
    const a = (Math.PI * i) / n - Math.PI / 2;
    const d = i % 2 ? r : R;
    pts.push(`${(cx + d * Math.cos(a)).toFixed(1)},${(cy + d * Math.sin(a)).toFixed(1)}`);
  }
  return pts.join(" ");
}

const FLAME_OUT = "M50 10 C60 28 78 36 78 58 C78 77 66 90 50 90 C34 90 22 77 22 60 C22 46 30 38 35 27 C40 38 44 41 46 44 C44 31 46 21 50 10Z";
const FLAME_IN = "M50 40 C56 50 65 55 65 67 C65 77 58 84 50 84 C42 84 35 77 35 68 C35 60 41 56 44 49 C46 53 48 55 49 57 C48 50 48 46 50 40Z";

const SHAPES: Record<string, string> = {
  // a sprout in a mound of soil
  Easy: `
    <ellipse cx="50" cy="80" rx="27" ry="9" fill="#9a6440"/>
    <rect x="46.5" y="44" width="7" height="37" rx="3.5" fill="#5aa338"/>
    <path d="M50 54 C35 56 20 47 17 29 C33 27 48 36 50 54Z" fill="#9edb5c"/>
    <path d="M50 47 C58 30 74 21 88 24 C86 42 69 51 50 47Z" fill="#7cc443"/>`,
  // a barrel drum with studs
  Normal: `
    <path d="M22 38 L78 38 C83 54 83 66 78 82 L22 82 C17 66 17 54 22 38Z" fill="#3a9fd9"/>
    <path d="M20.5 60 L79.5 60" fill="none"/>
    <ellipse cx="50" cy="38" rx="28" ry="10" fill="#f6ecd8"/>
    <circle cx="30" cy="49" r="3.2" fill="#ffd54a"/><circle cx="43" cy="51" r="3.2" fill="#ffd54a"/>
    <circle cx="57" cy="51" r="3.2" fill="#ffd54a"/><circle cx="70" cy="49" r="3.2" fill="#ffd54a"/>
    <circle cx="30" cy="72" r="3.2" fill="#ffd54a"/><circle cx="43" cy="74" r="3.2" fill="#ffd54a"/>
    <circle cx="57" cy="74" r="3.2" fill="#ffd54a"/><circle cx="70" cy="72" r="3.2" fill="#ffd54a"/>`,
  // crossed drumsticks over a burst
  Hard: `
    <polygon points="${star(50, 54, 36, 22, 9)}" fill="#ffc93c"/>
    <g transform="rotate(-38 50 54)"><rect x="45.5" y="12" width="9" height="76" rx="4.5" fill="#d98b45"/><circle cx="50" cy="15" r="8" fill="#f7e3c2"/></g>
    <g transform="rotate(38 50 54)"><rect x="45.5" y="12" width="9" height="76" rx="4.5" fill="#d98b45"/><circle cx="50" cy="15" r="8" fill="#f7e3c2"/></g>`,
  // a fire
  Oni: `
    <path d="${FLAME_OUT}" fill="#ff4a3d"/>
    <path d="${FLAME_IN}" fill="#ffae35"/>
    <ellipse cx="50" cy="73" rx="7" ry="9" fill="#fff0a6"/>`,
  // a violet fire with sparks
  Edit: `
    <polygon points="${star(82, 22, 10, 4, 4)}" fill="#ffe9ff"/>
    <polygon points="${star(18, 34, 7, 3, 4)}" fill="#ffe9ff"/>
    <path d="${FLAME_OUT}" fill="#8b4dff"/>
    <path d="${FLAME_IN}" fill="#e05cff"/>
    <ellipse cx="50" cy="73" rx="7" ry="9" fill="#ffe2ff"/>`,
};

export function courseIcon(course: string): string {
  const s = SHAPES[course] ?? SHAPES.Oni;
  return `<svg viewBox="0 0 100 100" aria-hidden="true">
    <g stroke="#fff" stroke-width="13" stroke-linejoin="round" stroke-linecap="round">${s}</g>
    <g stroke="${INK}" stroke-width="4.5" stroke-linejoin="round" stroke-linecap="round">${s}</g>
  </svg>`;
}

/** Your own icon files, if present (not in the repository): public/course-icons/<course>.png|webp|svg,
 * course = easy, normal, hard, oni, ura. */
const custom = new Map<string, string>();
const FILE: Record<string, string> = { Easy: "easy", Normal: "normal", Hard: "hard", Oni: "oni", Edit: "ura" };

export async function loadCustomIcons(): Promise<void> {
  await Promise.all(Object.entries(FILE).map(async ([course, name]) => {
    for (const ext of ["png", "webp", "svg"]) {
      const url = `./course-icons/${name}.${ext}`;
      try {
        const r = await fetch(url, { method: "HEAD" });
        if (r.ok && (r.headers.get("content-type") ?? "").startsWith("image/")) { custom.set(course, url); return; }
      } catch { /* not there */ }
    }
  }));
}

/** markup for a course icon: your file when there is one, else the drawn icon */
export function courseIconHtml(course: string): string {
  const url = custom.get(course);
  return url ? `<img src="${url}" alt="" draggable="false">` : courseIcon(course);
}
