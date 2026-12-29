/* GeoFS 4.0 Su-57 Felon — Live Interactive Glass Cockpit (HUD + Dual Panoramic MFDs + Tactical Radar) */
(function () {
    'use strict';

    if (window.geofsSu57Cockpit && window.geofsSu57Cockpit.__installed) {
        return;
    }

    const ROOT_ID = 'su57-cockpit-root';
    const STYLE_ID = 'su57-cockpit-style';
    const RADAR_RANGES_NM = [5, 10, 20, 40, 80];
    const RIGHT_PAGES = ['ENG', 'PFD', 'NAV'];
    const MODES = ['full', 'hud', 'off'];

    let root = null;
    let hudCanvas = null;
    let leftCanvas = null;
    let rightCanvas = null;
    let hudCtx = null;
    let leftCtx = null;
    let rightCtx = null;

    let visible = false;
    let mode = (window.GEOFS_SU57_CONFIG && window.GEOFS_SU57_CONFIG.cockpitMode) || 'full';
    let radarRangeIdx = 2; // 20 NM default
    let rightPageIdx = 0;  // ENG default
    let lockedCallsign = null;
    let rafId = null;
    let lastDraw = 0;

    // Math helpers
    const DEG = Math.PI / 180;
    const RAD = 180 / Math.PI;
    const norm360 = (a) => ((a % 360) + 360) % 360;
    const norm180 = (a) => {
        let d = norm360(a);
        if (d > 180) d -= 360;
        return d;
    };

    function haversineNM(lat1, lon1, lat2, lon2) {
        const R = 3440.065; // Earth radius in NM
        const dLat = (lat2 - lat1) * DEG;
        const dLon = (lon2 - lon1) * DEG;
        const a = Math.sin(dLat / 2) ** 2 +
            Math.cos(lat1 * DEG) * Math.cos(lat2 * DEG) * Math.sin(dLon / 2) ** 2;
        return 2 * R * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
    }

    function bearingDeg(lat1, lon1, lat2, lon2) {
        const y = Math.sin((lon2 - lon1) * DEG) * Math.cos(lat2 * DEG);
        const x = Math.cos(lat1 * DEG) * Math.sin(lat2 * DEG) -
            Math.sin(lat1 * DEG) * Math.cos(lat2 * DEG) * Math.cos((lon2 - lon1) * DEG);
        return norm360(Math.atan2(y, x) * RAD);
    }

    function readTelemetry() {
        const g = window.geofs || {};
        const ac = g.aircraft && g.aircraft.instance;
        const v = (g.animation && g.animation.values) || {};
        const lla = (ac && ac.llaLocation) || [0, 0, 0];
        const htr = (ac && ((ac.object3d && ac.object3d.htr) || ac.htr)) || [0, 0, 0];

        const kias = Number(v.kias ?? v.indicatedAirSpeed ?? 0) || 0;
        const tas = Number(v.tas ?? kias) || 0;
        const gs = Number(v.groundSpeedKnt ?? tas) || 0;
        const mach = Number(v.mach ?? (tas / 661.5)) || 0;
        const altFt = Number(v.altitude ?? (lla[2] * 3.28084)) || 0;
        const aglFt = Number(v.haglFeet ?? (altFt - (v.groundElevationFeet || 0))) || 0;
        const vsFpm = Number(v.climbrate ?? 0) || 0;
        const heading = norm360(Number(v.heading360 ?? v.heading ?? htr[0]) || 0);
        const pitch = Number(v.atilt ?? htr[1] ?? 0) || 0;
        const roll = Number(v.aroll ?? htr[2] ?? 0) || 0;
        const aoa = Number(v.aoa ?? 0) || 0;
        const gLoad = Number(v.loadFactor ?? v.gForce ?? 1) || 1;
        const throttle = Math.max(0, Math.min(1, Number(v.throttle ?? 0) || 0));
        const rpm = Number(v.rpm ?? throttle * 100) || 0;
        const gear = Number(v.gearPosition ?? 0) || 0;
        const flaps = Number(v.flapsPosition ?? v.flapsValue ?? 0) || 0;
        const airbrake = Number(v.airbrakesPosition ?? v.airbrake ?? 0) || 0;
        const brakesOn = Boolean(v.brakesOn || (ac && ac.brakesOn));
        const stall = Boolean(v.stall || Math.abs(aoa) > 22);
        const overspeed = Boolean(mach > 2.05 || kias > 780);
        const apOn = Boolean(g.autopilot && g.autopilot.on);
        const fuel = (ac && typeof ac.fuel === 'number') ? Math.max(0, Math.min(1, ac.fuel)) : 0.78;
        const windSpd = Number((g.weather && g.weather.windSpeed) ?? 0) || 0;
        const windDir = Number((g.weather && g.weather.windDirection) ?? 0) || 0;

        // Active flight plan waypoint
        let wp = null;
        let route = [];
        try {
            const fp = g.flightPlan;
            if (fp && Array.isArray(fp.waypoints) && fp.waypoints.length > 0) {
                route = fp.waypoints.filter(w => w && typeof w.lat === 'number' && typeof w.lon === 'number');
                const idx = typeof fp.selectedWaypointIndex === 'number' ? fp.selectedWaypointIndex : 0;
                const active = route[idx] || route[0];
                if (active) {
                    const dist = haversineNM(lla[0], lla[1], active.lat, active.lon);
                    const brg = bearingDeg(lla[0], lla[1], active.lat, active.lon);
                    wp = {
                        ident: active.ident || active.name || `WP${idx + 1}`,
                        distNM: dist,
                        brgDeg: brg,
                        relBrg: norm180(brg - heading),
                        eteMin: gs > 30 ? (dist / gs) * 60 : null
                    };
                }
            }
        } catch (_) {}

        // Multiplayer contacts for GMRP/GCRP tactical radar
        const contacts = [];
        try {
            const mp = window.multiplayer && window.multiplayer.visibleUsers;
            if (mp && typeof mp === 'object') {
                for (const u of Object.values(mp)) {
                    if (!u || !u.referencePoint || !Array.isArray(u.referencePoint.lla)) continue;
                    const ulla = u.referencePoint.lla;
                    const dist = haversineNM(lla[0], lla[1], ulla[0], ulla[1]);
                    const brg = bearingDeg(lla[0], lla[1], ulla[0], ulla[1]);
                    const uAltFt = (ulla[2] || 0) * 3.28084;
                    const uHdg = norm360(Number(u.heading) || 0);
                    // Aspect relative to us: bearing from target to us vs target heading
                    const brgToUs = norm360(brg + 180);
                    const aspectOff = Math.abs(norm180(uHdg - brgToUs));
                    const aspect = aspectOff < 45 ? 'HOT' : (aspectOff > 135 ? 'COLD' : 'FLANK');
                    contacts.push({
                        callsign: String(u.callsign || 'UNK').slice(0, 12),
                        lat: ulla[0],
                        lon: ulla[1],
                        altFt: uAltFt,
                        fl: Math.round(uAltFt / 100),
                        hdg: uHdg,
                        distNM: dist,
                        brgDeg: brg,
                        relBrg: norm180(brg - heading),
                        aspect
                    });
                }
                contacts.sort((a, b) => a.distNM - b.distNM);
            }
        } catch (_) {}

        return {
            lla, kias, tas, gs, mach, altFt, aglFt, vsFpm,
            heading, pitch, roll, aoa, gLoad,
            throttle, rpm, gear, flaps, airbrake, brakesOn,
            stall, overspeed, apOn, fuel, windSpd, windDir,
            wp, route, contacts
        };
    }

    // -----------------------------------------------------------------------
    // CSS & DOM Construction
    // -----------------------------------------------------------------------
    function ensureStyles() {
        if (document.getElementById(STYLE_ID)) return;
        const style = document.createElement('style');
        style.id = STYLE_ID;
        style.textContent = `
#${ROOT_ID} {
    position: fixed;
    inset: 0;
    z-index: 40;
    pointer-events: none;
    user-select: none;
    font-family: 'Courier New', ui-monospace, Menlo, monospace;
}
#${ROOT_ID}.mode-off { display: none !important; }
#${ROOT_ID} .su57-hud-frame {
    position: fixed;
    left: 50%;
    top: 8%;
    width: min(460px, 46vw);
    height: min(330px, 42vh);
    transform: translateX(-50%);
    border-left: 3px solid rgba(28, 34, 42, 0.85);
    border-right: 3px solid rgba(28, 34, 42, 0.85);
    border-top: 2px solid rgba(90, 255, 165, 0.25);
    border-radius: 18px 18px 8px 8px;
    background: linear-gradient(180deg, rgba(20, 72, 46, 0.08), rgba(14, 48, 32, 0.04));
    box-shadow: inset 0 0 28px rgba(70, 255, 140, 0.08);
    overflow: hidden;
}
#${ROOT_ID} .su57-hud-frame canvas {
    width: 100%;
    height: 100%;
    display: block;
}
#${ROOT_ID} .su57-glareshield {
    position: fixed;
    left: 0;
    right: 0;
    bottom: 0;
    height: min(295px, 36vh);
    background:
        radial-gradient(ellipse 85% 45% at 50% 0%, rgba(44, 52, 62, 0.96), rgba(18, 22, 27, 0.99) 70%),
        linear-gradient(180deg, #1b2027, #0e1116);
    border-top: 3px solid #2f3844;
    border-radius: 36% 36% 0 0 / 28px 28px 0 0;
    box-shadow: 0 -10px 30px rgba(0, 0, 0, 0.6);
    display: flex;
    align-items: stretch;
    justify-content: center;
    gap: 14px;
    padding: 26px 24px 12px;
    box-sizing: border-box;
    pointer-events: auto;
}
#${ROOT_ID}.mode-hud .su57-glareshield { display: none; }
#${ROOT_ID} .su57-mfd {
    flex: 1 1 0;
    max-width: 410px;
    min-width: 240px;
    background: #060b0f;
    border: 4px solid #2a333e;
    border-radius: 10px;
    box-shadow: inset 0 0 18px rgba(0, 0, 0, 0.9), 0 0 0 1px #101418;
    display: flex;
    flex-direction: column;
    overflow: hidden;
}
#${ROOT_ID} .su57-mfd canvas {
    width: 100%;
    height: 100%;
    flex: 1 1 auto;
    min-height: 0;
    display: block;
}
#${ROOT_ID} .su57-mfd-bar {
    display: flex;
    gap: 4px;
    padding: 4px 6px;
    background: #141920;
    border-top: 1px solid #2b3542;
}
#${ROOT_ID} .su57-btn {
    flex: 1 1 auto;
    padding: 3px 5px;
    font: 700 10px/1.2 ui-monospace, Menlo, monospace;
    letter-spacing: 0.4px;
    color: #9edcb4;
    background: #1d2530;
    border: 1px solid #384658;
    border-radius: 4px;
    cursor: pointer;
    text-align: center;
}
#${ROOT_ID} .su57-btn:hover { background: #293646; color: #eafff2; }
#${ROOT_ID} .su57-btn.active {
    background: #184a32;
    border-color: #4eff92;
    color: #dcffe8;
}
#${ROOT_ID} .su57-center-stack {
    width: 132px;
    flex: 0 0 132px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 6px;
    padding: 4px 2px;
}
#${ROOT_ID} .su57-annun-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 5px;
}
#${ROOT_ID} .su57-annun {
    padding: 5px 4px;
    border-radius: 4px;
    background: #15191f;
    border: 1px solid #2e3744;
    color: #4a5768;
    font: 700 10px/1.1 ui-monospace, Menlo, monospace;
    text-align: center;
    cursor: pointer;
}
#${ROOT_ID} .su57-annun.ok { background: #0f3a24; border-color: #36e57b; color: #8dffb5; }
#${ROOT_ID} .su57-annun.warn { background: #4a350a; border-color: #ffb830; color: #ffe08a; }
#${ROOT_ID} .su57-annun.crit { background: #521414; border-color: #ff4a4a; color: #ffc6c6; }
#${ROOT_ID} .su57-braa {
    flex: 1 1 auto;
    background: #070d12;
    border: 1px solid #2c3c4c;
    border-radius: 6px;
    padding: 5px 6px;
    color: #6df3a8;
    font: 700 10px/1.35 ui-monospace, Menlo, monospace;
    overflow: hidden;
}
#${ROOT_ID} .su57-braa-title { color: #8ec5ff; font-size: 9px; letter-spacing: 0.6px; }
#${ROOT_ID} .su57-canopy-rail-l,
#${ROOT_ID} .su57-canopy-rail-r {
    position: fixed;
    top: -10px;
    width: 18px;
    height: 110vh;
    background: linear-gradient(90deg, rgba(16, 20, 26, 0.72), rgba(40, 48, 58, 0.25), transparent);
    pointer-events: none;
}
#${ROOT_ID} .su57-canopy-rail-l { left: -4px; transform: rotate(9deg); transform-origin: top left; }
#${ROOT_ID} .su57-canopy-rail-r { right: -4px; transform: rotate(-9deg) scaleX(-1); transform-origin: top right; }
#${ROOT_ID}.mode-hud .su57-canopy-rail-l,
#${ROOT_ID}.mode-hud .su57-canopy-rail-r { display: none; }
#${ROOT_ID} .su57-tag {
    position: fixed;
    top: 10px;
    left: 12px;
    font: 700 10px/1.2 ui-monospace, Menlo, monospace;
    color: rgba(110, 255, 175, 0.78);
    background: rgba(10, 18, 16, 0.55);
    padding: 3px 7px;
    border-radius: 4px;
    border: 1px solid rgba(78, 255, 146, 0.25);
    pointer-events: auto;
    cursor: pointer;
}
`;
        (document.head || document.documentElement).appendChild(style);
    }

    function createDOM() {
        if (root) return root;
        ensureStyles();
        const parent = document.body || document.documentElement;
        if (!parent) return null;

        root = document.createElement('div');
        root.id = ROOT_ID;
        root.style.display = 'none';
        root.innerHTML = `
            <div class="su57-canopy-rail-l"></div>
            <div class="su57-canopy-rail-r"></div>
            <div class="su57-tag" data-act="mode" title="Click or press Alt+Shift+C to switch cockpit mode">SU-57 COCKPIT: FULL (Alt+Shift+C)</div>
            <div class="su57-hud-frame"><canvas id="su57-hud-cv" width="460" height="330"></canvas></div>
            <div class="su57-glareshield">
                <div class="su57-mfd">
                    <canvas id="su57-mfd-l" width="380" height="230"></canvas>
                    <div class="su57-mfd-bar">
                        <button class="su57-btn" data-act="rng-dn">RNG-</button>
                        <button class="su57-btn active" data-act="rng-val">20 NM</button>
                        <button class="su57-btn" data-act="rng-up">RNG+</button>
                        <button class="su57-btn" data-act="lock">LOCK TGT</button>
                        <button class="su57-btn" data-act="unlock">CLR</button>
                    </div>
                </div>
                <div class="su57-center-stack">
                    <div class="su57-annun-grid">
                        <div class="su57-annun" data-annun="master">MSTR</div>
                        <div class="su57-annun" data-annun="ap" data-act="ap">AP</div>
                        <div class="su57-annun" data-annun="gear" data-act="gear">GEAR</div>
                        <div class="su57-annun" data-annun="flaps" data-act="flaps">FLAP</div>
                        <div class="su57-annun" data-annun="ab">AB</div>
                        <div class="su57-annun" data-annun="brk" data-act="brk">BRK</div>
                    </div>
                    <div class="su57-braa">
                        <div class="su57-braa-title">TACTICAL BRAA</div>
                        <div id="su57-braa-body">NO LOCK<br>Press LOCK TGT<br>or Alt+Shift+T</div>
                    </div>
                </div>
                <div class="su57-mfd">
                    <canvas id="su57-mfd-r" width="380" height="230"></canvas>
                    <div class="su57-mfd-bar">
                        <button class="su57-btn active" data-page="ENG">ENG</button>
                        <button class="su57-btn" data-page="PFD">PFD</button>
                        <button class="su57-btn" data-page="NAV">NAV</button>
                        <button class="su57-btn" data-act="mode">VIEW</button>
                    </div>
                </div>
            </div>
        `;
        parent.appendChild(root);

        hudCanvas = root.querySelector('#su57-hud-cv');
        leftCanvas = root.querySelector('#su57-mfd-l');
        rightCanvas = root.querySelector('#su57-mfd-r');
        hudCtx = hudCanvas.getContext('2d');
        leftCtx = leftCanvas.getContext('2d');
        rightCtx = rightCanvas.getContext('2d');

        // Interactive cockpit buttons
        root.addEventListener('click', (e) => {
            const btn = e.target.closest('[data-act], [data-page]');
            if (!btn) return;
            e.stopPropagation();
            const page = btn.getAttribute('data-page');
            if (page) {
                setRightPage(page);
                return;
            }
            const act = btn.getAttribute('data-act');
            if (act === 'mode') cycleMode();
            else if (act === 'rng-dn') setRadarRangeIdx(radarRangeIdx - 1);
            else if (act === 'rng-up') setRadarRangeIdx(radarRangeIdx + 1);
            else if (act === 'lock') lockNextTarget();
            else if (act === 'unlock') { lockedCallsign = null; }
            else if (act === 'ap') triggerControl('ap');
            else if (act === 'gear') triggerControl('gear');
            else if (act === 'flaps') triggerControl('flaps');
            else if (act === 'brk') triggerControl('brk');
        });

        applyModeClass();
        return root;
    }

    function triggerControl(kind) {
        const g = window.geofs;
        const c = g && g.controls;
        try {
            if (kind === 'gear' && c && typeof c.setGear === 'function') {
                const pos = Number(g.animation && g.animation.values && g.animation.values.gearPosition) || 0;
                c.setGear(pos > 0.5 ? 0 : 1);
            } else if (kind === 'flaps' && c && typeof c.setFlaps === 'function') {
                const f = Number(g.animation && g.animation.values && g.animation.values.flapsPosition) || 0;
                c.setFlaps(f > 0.5 ? 0 : 1);
            } else if (kind === 'brk' && c && typeof c.toggleBrakes === 'function') {
                c.toggleBrakes();
            } else if (kind === 'ap' && g && g.autopilot && typeof g.autopilot.turnOn === 'function') {
                if (g.autopilot.on) g.autopilot.turnOff();
                else g.autopilot.turnOn();
            }
        } catch (_) {}
    }

    function applyModeClass() {
        if (!root) return;
        root.classList.remove('mode-full', 'mode-hud', 'mode-off');
        root.classList.add('mode-' + mode);
        const tag = root.querySelector('.su57-tag');
        if (tag) {
            tag.textContent = `SU-57 COCKPIT: ${mode.toUpperCase()} (Alt+Shift+C)`;
        }
    }

    function setMode(m) {
        if (MODES.includes(m)) mode = m;
        applyModeClass();
    }

    function cycleMode() {
        const idx = (MODES.indexOf(mode) + 1) % MODES.length;
        mode = MODES[idx];
        applyModeClass();
    }

    function setRadarRangeIdx(idx) {
        radarRangeIdx = Math.max(0, Math.min(RADAR_RANGES_NM.length - 1, idx));
        if (root) {
            const b = root.querySelector('[data-act="rng-val"]');
            if (b) b.textContent = `${RADAR_RANGES_NM[radarRangeIdx]} NM`;
        }
    }

    function setRightPage(page) {
        const idx = RIGHT_PAGES.indexOf(page);
        if (idx === -1) return;
        rightPageIdx = idx;
        if (root) {
            root.querySelectorAll('[data-page]').forEach((el) => {
                el.classList.toggle('active', el.getAttribute('data-page') === page);
            });
        }
    }

    function lockNextTarget() {
        const t = readTelemetry();
        if (!t.contacts.length) {
            lockedCallsign = null;
            return null;
        }
        if (!lockedCallsign) {
            lockedCallsign = t.contacts[0].callsign;
            return lockedCallsign;
        }
        const i = t.contacts.findIndex((c) => c.callsign === lockedCallsign);
        const next = t.contacts[(i + 1) % t.contacts.length];
        lockedCallsign = next ? next.callsign : null;
        return lockedCallsign;
    }

    // -----------------------------------------------------------------------
    // HUD Drawing
    // -----------------------------------------------------------------------
    function drawHUD(t) {
        const ctx = hudCtx;
        const W = hudCanvas.width;
        const H = hudCanvas.height;
        const cx = W / 2;
        const cy = H / 2 + 6;
        const gColor = '#4cff8c';
        ctx.clearRect(0, 0, W, H);
        ctx.strokeStyle = gColor;
        ctx.fillStyle = gColor;
        ctx.lineWidth = 1.6;
        ctx.font = 'bold 12px ui-monospace, Menlo, monospace';
        ctx.shadowColor = 'rgba(76, 255, 140, 0.45)';
        ctx.shadowBlur = 4;

        // Horizon & pitch ladder (clipped to center window)
        ctx.save();
        ctx.beginPath();
        ctx.rect(74, 48, W - 148, H - 92);
        ctx.clip();

        ctx.translate(cx, cy);
        ctx.rotate(-t.roll * DEG);
        const pxPerDeg = 4.2;
        const yOff = t.pitch * pxPerDeg;

        // Horizon line
        ctx.beginPath();
        ctx.moveTo(-125, yOff);
        ctx.lineTo(-22, yOff);
        ctx.moveTo(22, yOff);
        ctx.lineTo(125, yOff);
        ctx.stroke();

        // Pitch bars every 5 deg
        ctx.font = 'bold 10px ui-monospace, Menlo, monospace';
        for (let p = -40; p <= 40; p += 5) {
            if (p === 0) continue;
            const y = yOff - p * pxPerDeg;
            if (y < -150 || y > 150) continue;
            ctx.setLineDash(p < 0 ? [5, 4] : []);
            ctx.beginPath();
            ctx.moveTo(-54, y); ctx.lineTo(-20, y); ctx.lineTo(-20, y + (p > 0 ? 5 : -5));
            ctx.moveTo(54, y);  ctx.lineTo(20, y);  ctx.lineTo(20, y + (p > 0 ? 5 : -5));
            ctx.stroke();
            ctx.setLineDash([]);
            ctx.textAlign = 'right';
            ctx.fillText(String(Math.abs(p)), -58, y + 3);
            ctx.textAlign = 'left';
            ctx.fillText(String(Math.abs(p)), 58, y + 3);
        }
        ctx.restore();

        // Aircraft waterline / boresight symbol
        ctx.beginPath();
        ctx.moveTo(cx - 18, cy); ctx.lineTo(cx - 6, cy); ctx.lineTo(cx - 3, cy + 5);
        ctx.lineTo(cx, cy); ctx.lineTo(cx + 3, cy + 5); ctx.lineTo(cx + 6, cy); ctx.lineTo(cx + 18, cy);
        ctx.stroke();

        // Flight path vector (approximate via AoA)
        const fpvY = Math.max(60, Math.min(H - 60, cy + t.aoa * 3.0));
        ctx.beginPath();
        ctx.arc(cx, fpvY, 5, 0, Math.PI * 2);
        ctx.moveTo(cx - 14, fpvY); ctx.lineTo(cx - 5, fpvY);
        ctx.moveTo(cx + 5, fpvY);  ctx.lineTo(cx + 14, fpvY);
        ctx.moveTo(cx, fpvY - 5);  ctx.lineTo(cx, fpvY - 11);
        ctx.stroke();

        // Heading tape (top)
        ctx.save();
        ctx.beginPath();
        ctx.rect(cx - 125, 10, 250, 28);
        ctx.clip();
        const pxPerHdg = 4.5;
        const startH = Math.floor((t.heading - 30) / 5) * 5;
        ctx.textAlign = 'center';
        ctx.font = 'bold 11px ui-monospace, Menlo, monospace';
        for (let h = startH; h <= startH + 65; h += 5) {
            const dx = (h - t.heading) * pxPerHdg;
            const x = cx + dx;
            const isMajor = h % 10 === 0;
            ctx.beginPath();
            ctx.moveTo(x, 35);
            ctx.lineTo(x, isMajor ? 25 : 30);
            ctx.stroke();
            if (isMajor) {
                const lbl = String(norm360(h)).padStart(3, '0');
                ctx.fillText(lbl, x, 22);
            }
        }
        ctx.restore();
        // Heading caret box
        ctx.fillStyle = 'rgba(0, 20, 10, 0.7)';
        ctx.fillRect(cx - 22, 34, 44, 16);
        ctx.strokeRect(cx - 22, 34, 44, 16);
        ctx.fillStyle = gColor;
        ctx.textAlign = 'center';
        ctx.font = 'bold 12px ui-monospace, Menlo, monospace';
        ctx.fillText(String(Math.round(t.heading)).padStart(3, '0'), cx, 46);

        // Airspeed readout (left)
        ctx.textAlign = 'right';
        ctx.strokeRect(14, cy - 13, 56, 26);
        ctx.font = 'bold 14px ui-monospace, Menlo, monospace';
        ctx.fillText(String(Math.round(t.kias)), 64, cy + 5);
        ctx.font = 'bold 10px ui-monospace, Menlo, monospace';
        ctx.textAlign = 'left';
        ctx.fillText(`M ${t.mach.toFixed(2)}`, 16, cy + 32);
        ctx.fillText(`G ${t.gLoad.toFixed(1)}`, 16, cy - 22);
        ctx.fillText(`A ${t.aoa.toFixed(1)}°`, 16, cy - 36);
        ctx.fillText(`THR ${Math.round(t.throttle * 100)}${t.throttle > 0.88 ? ' AB' : ''}`, 16, H - 18);

        // Altitude & VSI readout (right)
        ctx.textAlign = 'right';
        ctx.strokeRect(W - 76, cy - 13, 62, 26);
        ctx.font = 'bold 13px ui-monospace, Menlo, monospace';
        ctx.fillText(String(Math.round(t.altFt)), W - 20, cy + 5);
        ctx.font = 'bold 10px ui-monospace, Menlo, monospace';
        ctx.fillText(`R ${Math.max(0, Math.round(t.aglFt))}`, W - 16, cy + 32);
        const vsSign = t.vsFpm >= 0 ? '+' : '';
        ctx.fillText(`VS ${vsSign}${Math.round(t.vsFpm / 100) * 100}`, W - 16, cy - 22);

        // Waypoint cue (bottom center)
        if (t.wp) {
            ctx.textAlign = 'center';
            ctx.fillText(`${t.wp.ident}  ${Math.round(t.wp.brgDeg)}°  ${t.wp.distNM.toFixed(1)}NM`, cx, H - 18);
        }

        // Gear / Flaps / AP status strip bottom right
        ctx.textAlign = 'right';
        const flags = [];
        if (t.gear > 0.5) flags.push('GEAR');
        if (t.flaps > 0.1) flags.push('FLAP');
        if (t.airbrake > 0.1) flags.push('SB');
        if (t.apOn) flags.push('AP');
        ctx.fillText(flags.join(' '), W - 16, H - 18);

        // Stall / Overspeed caution
        if (t.stall || t.overspeed) {
            ctx.fillStyle = '#ff5252';
            ctx.textAlign = 'center';
            ctx.font = 'bold 14px ui-monospace, Menlo, monospace';
            ctx.fillText(t.stall ? 'STALL WARNING' : 'OVERSPEED', cx, 78);
        }
        ctx.shadowBlur = 0;
    }

    // -----------------------------------------------------------------------
    // Left MFD: Tactical Radar / RWR & Route Scope
    // -----------------------------------------------------------------------
    function drawLeftRadar(t) {
        const ctx = leftCtx;
        const W = leftCanvas.width;
        const H = leftCanvas.height;
        const cx = W / 2;
        const cy = H - 22;
        const maxR = Math.min(W * 0.46, H - 36);
        const rangeNM = RADAR_RANGES_NM[radarRangeIdx];

        ctx.fillStyle = '#050b0e';
        ctx.fillRect(0, 0, W, H);

        // Range arcs
        ctx.strokeStyle = 'rgba(76, 255, 140, 0.25)';
        ctx.lineWidth = 1;
        for (let i = 1; i <= 4; i++) {
            const r = (maxR * i) / 4;
            ctx.beginPath();
            ctx.arc(cx, cy, r, Math.PI, Math.PI * 2);
            ctx.stroke();
            ctx.fillStyle = 'rgba(110, 255, 175, 0.5)';
            ctx.font = '9px ui-monospace, Menlo, monospace';
            ctx.fillText(`${((rangeNM * i) / 4).toFixed(rangeNM < 10 ? 1 : 0)}`, cx + r - 12, cy - 4);
        }
        // Azimuth lines (±30°, ±60°, 0°)
        for (const az of [-60, -30, 0, 30, 60]) {
            const a = (az - 90) * DEG;
            ctx.beginPath();
            ctx.moveTo(cx, cy);
            ctx.lineTo(cx + Math.cos(a) * maxR, cy + Math.sin(a) * maxR);
            ctx.stroke();
        }

        // Plot flight plan route
        if (t.route.length > 0) {
            ctx.strokeStyle = 'rgba(100, 200, 255, 0.6)';
            ctx.lineWidth = 1.4;
            ctx.beginPath();
            let started = false;
            for (const w of t.route) {
                const dist = haversineNM(t.lla[0], t.lla[1], w.lat, w.lon);
                const brg = bearingDeg(t.lla[0], t.lla[1], w.lat, w.lon);
                const rel = norm180(brg - t.heading);
                const r = (dist / rangeNM) * maxR;
                const a = (rel - 90) * DEG;
                const x = cx + Math.cos(a) * r;
                const y = cy + Math.sin(a) * r;
                if (!started) { ctx.moveTo(x, y); started = true; }
                else ctx.lineTo(x, y);
            }
            ctx.stroke();
        }

        // Plot multiplayer traffic contacts
        let locked = null;
        for (const c of t.contacts) {
            if (c.callsign === lockedCallsign) locked = c;
            if (c.distNM > rangeNM) continue;
            const r = (c.distNM / rangeNM) * maxR;
            const a = (c.relBrg - 90) * DEG;
            const x = cx + Math.cos(a) * r;
            const y = cy + Math.sin(a) * r;
            if (y > cy + 4 || y < 8 || x < 8 || x > W - 8) continue;

            const isLocked = c.callsign === lockedCallsign;
            ctx.strokeStyle = isLocked ? '#ffcf40' : '#4cff8c';
            ctx.fillStyle = isLocked ? '#ffcf40' : '#4cff8c';
            ctx.lineWidth = isLocked ? 2 : 1.3;
            ctx.fillRect(x - 3, y - 3, 6, 6);
            if (isLocked) {
                ctx.strokeRect(x - 6, y - 6, 12, 12);
            }
            // Heading vector stub
            const vAng = (norm180(c.hdg - t.heading) - 90) * DEG;
            ctx.beginPath();
            ctx.moveTo(x, y);
            ctx.lineTo(x + Math.cos(vAng) * 12, y + Math.sin(vAng) * 12);
            ctx.stroke();

            ctx.font = 'bold 9px ui-monospace, Menlo, monospace';
            ctx.fillText(c.callsign, x + 7, y - 2);
            ctx.fillText(`FL${String(Math.max(0, c.fl)).padStart(3, '0')}`, x + 7, y + 7);
        }

        // Ownship chevron
        ctx.fillStyle = '#d4ffe4';
        ctx.beginPath();
        ctx.moveTo(cx, cy - 8);
        ctx.lineTo(cx - 5, cy + 3);
        ctx.lineTo(cx + 5, cy + 3);
        ctx.closePath();
        ctx.fill();

        // Header
        ctx.fillStyle = '#7ad4ff';
        ctx.font = 'bold 10px ui-monospace, Menlo, monospace';
        ctx.fillText(`RADAR  HDG ${String(Math.round(t.heading)).padStart(3, '0')}°`, 8, 14);
        ctx.fillStyle = '#4cff8c';
        ctx.textAlign = 'right';
        ctx.fillText(`TGT: ${t.contacts.length}  RNG ${rangeNM}NM`, W - 8, 14);
        ctx.textAlign = 'left';

        // Update BRAA readout box
        const braa = root.querySelector('#su57-braa-body');
        if (braa) {
            if (locked) {
                braa.innerHTML =
                    `<span style="color:#ffcf40">${locked.callsign}</span><br>` +
                    `BRG ${String(Math.round(locked.brgDeg)).padStart(3, '0')}°<br>` +
                    `RNG ${locked.distNM.toFixed(1)} NM<br>` +
                    `ALT FL${String(Math.max(0, locked.fl)).padStart(3, '0')}<br>` +
                    `ASP ${locked.aspect}`;
            } else {
                braa.innerHTML = `NO LOCK<br>${t.contacts.length} in range<br>LOCK TGT or<br>Alt+Shift+T`;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Right MFD: ENG / PFD / NAV Pages
    // -----------------------------------------------------------------------
    function drawBar(ctx, x, y, w, h, frac, label, valueText, color) {
        ctx.strokeStyle = 'rgba(130, 180, 160, 0.45)';
        ctx.lineWidth = 1;
        ctx.strokeRect(x, y, w, h);
        const fh = Math.max(0, Math.min(1, frac)) * (h - 2);
        ctx.fillStyle = color;
        ctx.fillRect(x + 1, y + h - 1 - fh, w - 2, fh);
        ctx.fillStyle = '#d9ffe8';
        ctx.font = 'bold 10px ui-monospace, Menlo, monospace';
        ctx.textAlign = 'center';
        ctx.fillText(label, x + w / 2, y + h + 13);
        ctx.fillText(valueText, x + w / 2, y - 5);
    }

    function drawRightENG(t) {
        const ctx = rightCtx;
        const W = rightCanvas.width;
        const H = rightCanvas.height;
        ctx.fillStyle = '#050b0e';
        ctx.fillRect(0, 0, W, H);
        ctx.fillStyle = '#7ad4ff';
        ctx.font = 'bold 10px ui-monospace, Menlo, monospace';
        ctx.textAlign = 'left';
        ctx.fillText('ENG / SYS — IZDELIYE-30 x2', 10, 15);

        const ab = t.throttle > 0.88;
        const egt = 480 + t.throttle * 440 + (ab ? 180 : 0);
        const thrPct = Math.round(t.throttle * 100);
        drawBar(ctx, 28,  46, 36, 130, t.throttle, 'L THR', `${thrPct}%`, ab ? '#ff9f40' : '#3ee680');
        drawBar(ctx, 78,  46, 36, 130, t.throttle, 'R THR', `${thrPct}%`, ab ? '#ff9f40' : '#3ee680');
        drawBar(ctx, 138, 46, 30, 130, egt / 1200, 'EGT', `${Math.round(egt)}°`, egt > 980 ? '#ff6448' : '#58c7ff');
        drawBar(ctx, 184, 46, 30, 130, t.fuel, 'FUEL', `${Math.round(t.fuel * 100)}%`, t.fuel < 0.2 ? '#ff6448' : '#4cff8c');

        // Right-side systems list
        ctx.textAlign = 'left';
        ctx.font = 'bold 11px ui-monospace, Menlo, monospace';
        const rows = [
            ['GEAR',  t.gear > 0.5 ? 'DOWN (3G)' : 'UP', t.gear > 0.5 ? '#4cff8c' : '#8aa2b8'],
            ['FLAPS', `${Math.round(t.flaps * 100)}%`, t.flaps > 0.1 ? '#ffcf40' : '#8aa2b8'],
            ['A/BRK', `${Math.round(t.airbrake * 100)}%`, t.airbrake > 0.1 ? '#ffcf40' : '#8aa2b8'],
            ['BRKS',  t.brakesOn ? 'SET' : 'REL', t.brakesOn ? '#ff9f40' : '#8aa2b8'],
            ['A/P',   t.apOn ? 'ENGAGED' : 'OFF', t.apOn ? '#4cff8c' : '#8aa2b8'],
            ['MACH',  t.mach.toFixed(2), '#d9ffe8'],
            ['G-LD',  `${t.gLoad.toFixed(1)} G`, t.gLoad > 7.5 ? '#ff6448' : '#d9ffe8'],
        ];
        rows.forEach(([k, val, col], i) => {
            const yy = 56 + i * 22;
            ctx.fillStyle = '#7c96a8';
            ctx.fillText(k, 236, yy);
            ctx.fillStyle = col;
            ctx.textAlign = 'right';
            ctx.fillText(val, W - 16, yy);
            ctx.textAlign = 'left';
        });
    }

    function drawRightPFD(t) {
        const ctx = rightCtx;
        const W = rightCanvas.width;
        const H = rightCanvas.height;
        const cx = W / 2;
        const cy = H / 2 + 8;

        ctx.fillStyle = '#050b0e';
        ctx.fillRect(0, 0, W, H);

        // Digital attitude ball
        ctx.save();
        ctx.beginPath();
        ctx.rect(58, 28, W - 116, H - 56);
        ctx.clip();
        ctx.translate(cx, cy);
        ctx.rotate(-t.roll * DEG);
        const yOff = t.pitch * 3.0;
        ctx.fillStyle = '#194f82';
        ctx.fillRect(-300, -300 + yOff, 600, 300);
        ctx.fillStyle = '#5c3c1e';
        ctx.fillRect(-300, yOff, 600, 300);
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(-260, yOff); ctx.lineTo(260, yOff);
        ctx.stroke();
        ctx.restore();

        // Fixed aircraft symbol
        ctx.strokeStyle = '#ffcf40';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(cx - 26, cy); ctx.lineTo(cx - 7, cy);
        ctx.moveTo(cx + 7, cy); ctx.lineTo(cx + 26, cy);
        ctx.arc(cx, cy, 3, 0, Math.PI * 2);
        ctx.stroke();

        // Side boxes
        ctx.fillStyle = '#050b0e';
        ctx.fillRect(4, cy - 15, 50, 30);
        ctx.fillRect(W - 54, cy - 15, 50, 30);
        ctx.strokeStyle = '#4cff8c';
        ctx.lineWidth = 1;
        ctx.strokeRect(4, cy - 15, 50, 30);
        ctx.strokeRect(W - 54, cy - 15, 50, 30);
        ctx.fillStyle = '#4cff8c';
        ctx.font = 'bold 12px ui-monospace, Menlo, monospace';
        ctx.textAlign = 'center';
        ctx.fillText(String(Math.round(t.kias)), 29, cy + 4);
        ctx.fillText(String(Math.round(t.altFt)), W - 29, cy + 4);
        ctx.fillStyle = '#7ad4ff';
        ctx.font = 'bold 10px ui-monospace, Menlo, monospace';
        ctx.textAlign = 'left';
        ctx.fillText(`PFD  HDG ${String(Math.round(t.heading)).padStart(3, '0')}°  VS ${Math.round(t.vsFpm)}`, 10, 15);
    }

    function drawRightNAV(t) {
        const ctx = rightCtx;
        const W = rightCanvas.width;
        const H = rightCanvas.height;
        const cx = 132;
        const cy = H / 2 + 8;
        const r = 82;

        ctx.fillStyle = '#050b0e';
        ctx.fillRect(0, 0, W, H);
        ctx.fillStyle = '#7ad4ff';
        ctx.font = 'bold 10px ui-monospace, Menlo, monospace';
        ctx.textAlign = 'left';
        ctx.fillText('NAV / HSI', 10, 15);

        // HSI compass ring
        ctx.strokeStyle = '#4cff8c';
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(cx, cy, r, 0, Math.PI * 2);
        ctx.stroke();

        ctx.font = 'bold 10px ui-monospace, Menlo, monospace';
        ctx.textAlign = 'center';
        for (let d = 0; d < 360; d += 30) {
            const ang = (norm180(d - t.heading) - 90) * DEG;
            ctx.beginPath();
            ctx.moveTo(cx + Math.cos(ang) * (r - 6), cy + Math.sin(ang) * (r - 6));
            ctx.lineTo(cx + Math.cos(ang) * r, cy + Math.sin(ang) * r);
            ctx.stroke();
            const lbl = d === 0 ? 'N' : d === 90 ? 'E' : d === 180 ? 'S' : d === 270 ? 'W' : String(d / 10);
            ctx.fillStyle = '#bfffd6';
            ctx.fillText(lbl, cx + Math.cos(ang) * (r - 17), cy + Math.sin(ang) * (r - 17) + 3);
        }

        // Waypoint bearing needle
        if (t.wp) {
            const ang = (t.wp.relBrg - 90) * DEG;
            ctx.strokeStyle = '#ff68e8';
            ctx.lineWidth = 2.2;
            ctx.beginPath();
            ctx.moveTo(cx - Math.cos(ang) * 28, cy - Math.sin(ang) * 28);
            ctx.lineTo(cx + Math.cos(ang) * (r - 8), cy + Math.sin(ang) * (r - 8));
            ctx.stroke();
        }

        // Right-side nav readouts
        ctx.textAlign = 'left';
        ctx.fillStyle = '#7c96a8';
        ctx.fillText('WPT', 238, 56);
        ctx.fillText('BRG', 238, 80);
        ctx.fillText('DST', 238, 104);
        ctx.fillText('ETE', 238, 128);
        ctx.fillText('WND', 238, 152);
        ctx.fillText('TAS', 238, 176);

        ctx.textAlign = 'right';
        ctx.fillStyle = t.wp ? '#ff8ef0' : '#8aa2b8';
        ctx.fillText(t.wp ? t.wp.ident : 'NONE', W - 16, 56);
        ctx.fillText(t.wp ? `${String(Math.round(t.wp.brgDeg)).padStart(3, '0')}°` : '---', W - 16, 80);
        ctx.fillText(t.wp ? `${t.wp.distNM.toFixed(1)} NM` : '---', W - 16, 104);
        ctx.fillText(t.wp && t.wp.eteMin != null ? `${Math.round(t.wp.eteMin)} MIN` : '---', W - 16, 128);
        ctx.fillStyle = '#7ad4ff';
        ctx.fillText(`${Math.round(t.windDir)}°/${Math.round(t.windSpd)}`, W - 16, 152);
        ctx.fillStyle = '#d9ffe8';
        ctx.fillText(`${Math.round(t.tas)} KT`, W - 16, 176);
    }

    function updateAnnunciators(t) {
        const set = (key, cls) => {
            const el = root.querySelector(`[data-annun="${key}"]`);
            if (!el) return;
            el.classList.remove('ok', 'warn', 'crit');
            if (cls) el.classList.add(cls);
        };
        set('master', t.stall || t.overspeed ? 'crit' : (t.fuel < 0.2 ? 'warn' : ''));
        set('ap', t.apOn ? 'ok' : '');
        set('gear', t.gear > 0.5 ? 'ok' : '');
        set('flaps', t.flaps > 0.1 ? 'warn' : '');
        set('ab', t.throttle > 0.88 ? 'warn' : '');
        set('brk', t.brakesOn ? 'warn' : '');
    }

    function renderFrame(ts) {
        if (!visible || !root) {
            rafId = null;
            return;
        }
        // Throttle to ~30 fps for zero performance hit on Cesium WebGL
        if (ts - lastDraw >= 33) {
            lastDraw = ts;
            if (mode !== 'off') {
                const t = readTelemetry();
                drawHUD(t);
                if (mode === 'full') {
                    drawLeftRadar(t);
                    const page = RIGHT_PAGES[rightPageIdx];
                    if (page === 'ENG') drawRightENG(t);
                    else if (page === 'PFD') drawRightPFD(t);
                    else drawRightNAV(t);
                    updateAnnunciators(t);
                }
            }
        }
        rafId = requestAnimationFrame(renderFrame);
    }

    function setVisible(show) {
        if (show) {
            createDOM();
            if (!root) return;
            visible = true;
            root.style.display = 'block';
            applyModeClass();
            if (!rafId && typeof requestAnimationFrame === 'function') {
                rafId = requestAnimationFrame(renderFrame);
            }
        } else {
            visible = false;
            if (root) root.style.display = 'none';
            if (rafId && typeof cancelAnimationFrame === 'function') {
                cancelAnimationFrame(rafId);
                rafId = null;
            }
        }
    }

    // Cockpit hotkeys: Alt+Shift+C cycles mode, Alt+Shift+T locks next radar target
    window.addEventListener('keydown', (e) => {
        if (!visible || !e.altKey || !e.shiftKey || e.ctrlKey || e.metaKey) return;
        const tgt = e.target;
        if (tgt && (tgt.tagName === 'INPUT' || tgt.tagName === 'TEXTAREA' || tgt.tagName === 'SELECT' || tgt.isContentEditable)) {
            return;
        }
        if (e.code === 'KeyC' || (e.key && e.key.toLowerCase() === 'c')) {
            e.preventDefault();
            cycleMode();
        } else if (e.code === 'KeyT' || (e.key && e.key.toLowerCase() === 't')) {
            e.preventDefault();
            lockNextTarget();
        }
    }, true);

    window.geofsSu57Cockpit = {
        __installed: true,
        setVisible,
        setMode,
        cycleMode,
        setRightPage,
        setRadarRangeIdx,
        lockNextTarget,
        readTelemetry,
        status: () => ({
            visible,
            mode,
            radarRangeNM: RADAR_RANGES_NM[radarRangeIdx],
            rightPage: RIGHT_PAGES[rightPageIdx],
            lockedCallsign
        })
    };
})();
