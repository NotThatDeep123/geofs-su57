# GeoFS 4.0 — Sukhoi Su-57 Felon (GitHub Repo + Tiny Loader + Glass Cockpit)

A modular, **Bespoke-style** GeoFS 4.0 aircraft addon where your browser only installs a **~2 KB loader userscript** (`geofs-su57-loader.user.js`). Everything else — the `manifest.json`, **Su-57 Felon 3D model**, **menu thumbnail**, **Aircraft menu integration**, and **live interactive glass cockpit** — pulls directly from your GitHub repository.

![Su-57 Felon 6-angle preview](previews/su57_preview.png)

## Repository Layout

```text
geofs-su57/
├── geofs-su57-loader.user.js  # Tiny (~2 KB) Tampermonkey bootstrapper
├── manifest.json              # Version, menuId, donor ID, asset & script list
├── src/
│   ├── su57.js                # Aircraft menu entry, remote GLB loader, pose sync
│   └── cockpit.js             # Live Su-57 glass cockpit (HUD + Radar + Dual MFDs)
├── models/
│   ├── su57_felon.glb         # Exterior glTF 2.0 model (27 named parts, PBR pixel camo)
│   └── su57_thumb.png         # 320x180 Aircraft menu thumbnail
├── previews/                  # Rendered verification views & textures
└── tools/                     # Python + NumPy procedural 3D generator & previewer
```

## Installation (Tiny 2.6 KB Loader)

1. Install [Tampermonkey](https://www.tampermonkey.net/) or [Violentmonkey](https://violentmonkey.github.io/).
2. Create a new script, paste the contents of [geofs-su57-loader.user.js](geofs-su57-loader.user.js), and save.
   - Already configured to pull from `https://cdn.jsdelivr.net/gh/NotThatDeep123/geofs-su57@main/`.
   - *(Tip: swap to `https://raw.githubusercontent.com/NotThatDeep123/geofs-su57/main/` while actively testing new commits.)*
3. Open `https://www.geo-fs.com/geofs.php`, click **AIRCRAFT**, and select **Sukhoi Su-57 Felon** (right below **Sukhoi Su-35**).

## Functioning Su-57 Glass Cockpit (`src/cockpit.js`)

Automatically activates in **Cockpit view** while flying the Su-57 (hiding the exterior mesh cleanly):

- **Wide Holographic HUD (emerald collimator):** Live horizon & pitch ladder, bank rotation, waterline & flight path vector, heading tape, IAS / Mach / G-load / AoA / Throttle + AB readout, barometric & radio altitude, VSI, active `flightPlan` waypoint cue, stall/overspeed warnings, and GEAR/FLAP/SB/AP status flags.
- **Left Panoramic MFD — Tactical Radar (GMRP/GCRP ready):** Heading-up scope plotting live `multiplayer.visibleUsers` traffic with callsigns, flight levels (`FL`), heading vectors, selectable range (`5 / 10 / 20 / 40 / 80 NM`), active `flightPlan` route lines, and **Target Lock (`LOCK TGT` or `Alt+Shift+T`)** showing live **BRAA** (`Bearing / Range / Altitude / Aspect: HOT/FLANK/COLD`).
- **Right Panoramic MFD — Switchable `ENG` / `PFD` / `NAV` pages:**
  - **ENG:** Twin Izdeliye-30 throttle/AB gauges, simulated EGT, fuel %, Gear 3-green, Flaps, Airbrake, Brakes, A/P, Mach, and G-load.
  - **PFD:** Digital sky/ground attitude indicator, IAS/ALT boxes, heading, and VSI.
  - **NAV:** Rotating HSI compass rose, magenta waypoint bearing needle, WPT ID, BRG, DST, ETE, wind, and TAS.
- **Interactive Glareshield Annunciators:** Clickable `AP`, `GEAR`, `FLAP`, `BRK`, plus `MSTR` caution and `AB` glow.

## Controls & Hotkeys

| Control | Action |
| --- | --- |
| **AIRCRAFT → Sukhoi Su-57 Felon** | Selects the Su-57 (uses free **F/A-18F Super Hornet** `id: 27` flight physics underneath; picking any other aircraft switches cleanly back). |
| **`Alt+Shift+5`** | Toggle Su-57 on/off anytime. |
| **`Alt+Shift+C`** (or click top-left tag / `VIEW`) | Cycle cockpit mode: **FULL** → **HUD ONLY** → **OFF**. |
| **`Alt+Shift+T`** (or click `LOCK TGT`) | Cycle/lock nearest multiplayer radar contact for live BRAA. |
| **Right-click `SU-57: ON`** (top-right) | Quick controls: cycle cockpit mode, rotate `+90°`, height `±0.5m`, scale `±0.1`, return to donor jet. |

## Rebuilding the 3D Model & Thumbnail

```bash
python3 tools/generate_su57.py
python3 tools/render_thumb.py
```

Whenever you push updates to GitHub, **every user automatically pulls the latest version** on refresh without ever updating their Tampermonkey script!

## License

Released under the [MIT License](LICENSE).
