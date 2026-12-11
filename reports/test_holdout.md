# Test holdout selection

**Date:** 2026-06-18
**Seed:** 42
**Golden:** 10 (manual play-test)
**Test:** 50 (metrics only)

## Rules

- Never include in `train_ids` or early-stop `val` selection
- `golden_ids` ⊆ `test_ids`
- Eligible: full quad, genre+section context, no chart overrun

## Pack distribution (test)

- 01 Pop: 7
- 02 Anime: 7
- 03 Vocaloid: 6
- 04 Children and Folk: 6
- 05 Variety: 6
- 06 Classical: 6
- 07 Game Music: 6
- 09 Namco Original: 6

**Variable BPM:** 24 / 50

## Golden set (play-test)

- `01 Pop/Atarashii Hikari` — 01 Pop, 131.41s, BPM 181.76, vbp=True, types=8
- `02 Anime/Cotton Candy Ei-Ei-Oh` — 02 Anime, 124.41s, BPM 168.0, vbp=True, types=8
- `03 Vocaloid/Geragera to Warauna` — 03 Vocaloid, 176.02s, BPM 180.0, vbp=True, types=8
- `04 Children and Folk/Fun! Fun! Fun! ～Yume∞～` — 04 Children and Folk, 87.97s, BPM 165.0, vbp=False, types=9
- `05 Variety/Cirno's Perfect Math Time` — 05 Variety, 129.84s, BPM 180.0, vbp=True, types=8
- `06 Classical/Charlie Dash!` — 06 Classical, 133.45s, BPM 160.0, vbp=True, types=8
- `07 Game Music/CHAOTiC BATTLE` — 07 Game Music, 151.42s, BPM 145.0, vbp=True, types=8
- `09 Namco Original/CRUXNAUT` — 09 Namco Original, 141.84s, BPM 303.0, vbp=False, types=8
- `09 Namco Original/Dark Ex Machina` — 09 Namco Original, 159.16s, BPM 176.5, vbp=True, types=8
- `04 Children and Folk/Sakura -Haru-` — 04 Children and Folk, 88.07s, BPM 98.0, vbp=True, types=8

## Full test ids

- `01 Pop/Atarashii Hikari` ★
- `01 Pop/Hana Furumai`
- `01 Pop/Iiko Shinkaron`
- `01 Pop/Marksman`
- `01 Pop/PECORI NIGHT`
- `01 Pop/SPEED KING`
- `01 Pop/Soup`
- `02 Anime/Cotton Candy Ei-Ei-Oh` ★
- `02 Anime/Guren no Yumiya`
- `02 Anime/Miracle☆Travel`
- `02 Anime/New Genesis`
- `02 Anime/Onegai Muscle`
- `02 Anime/Ultraman Ginga no Uta`
- `02 Anime/Yo-kai Taisou Dai Ichi`
- `03 Vocaloid/Geragera to Warauna` ★
- `03 Vocaloid/Ghost Mask`
- `03 Vocaloid/Jinsei Reset Button`
- `03 Vocaloid/LOVE × LOVE Whistle`
- `03 Vocaloid/Senbonzakura`
- `03 Vocaloid/Yobanashi Deceive`
- `04 Children and Folk/Fun! Fun! Fun! ～Yume∞～` ★
- `04 Children and Folk/Hitorigotsu Band Ver`
- `04 Children and Folk/Kumamoto Surprise! Kumamon Gymnastics`
- `04 Children and Folk/Medaka no Kyoudai`
- `04 Children and Folk/Russian Folk Medley`
- `04 Children and Folk/Sakura -Haru-` ★
- `05 Variety/Cirno's Perfect Math Time` ★
- `05 Variety/Gonna Fly Now`
- `05 Variety/Help me Saitama 2000`
- `05 Variety/Indiana Jones Theme`
- `05 Variety/NeGa PoSi Love Call`
- `05 Variety/Senbonzakura -Sachiko Kobayashi Version-`
- `06 Classical/Charlie Dash!` ★
- `06 Classical/Fuji no Yama`
- `06 Classical/Mars`
- `06 Classical/Nocturne Op. 9-2`
- `06 Classical/Toccata and Fugue and Rock`
- `06 Classical/Utsukushiku Isogashiki Danube`
- `07 Game Music/CHAOTiC BATTLE` ★
- `07 Game Music/Ghosts ‘n Goblins Overworld Remix`
- `07 Game Music/Ikazuchi`
- `07 Game Music/TD -28619029byte remix-`
- `07 Game Music/Unite the Force`
- `07 Game Music/Valsqotch`
- `09 Namco Original/CRUXNAUT` ★
- `09 Namco Original/Dairokuten Maou`
- `09 Namco Original/Dark Ex Machina` ★
- `09 Namco Original/Hikari no Kanata e -Long Version-`
- `09 Namco Original/Shouyu de Show You!`
- `09 Namco Original/vs VIGVANGS`
