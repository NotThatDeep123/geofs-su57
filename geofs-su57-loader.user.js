// ==UserScript==
// @name         GeoFS 4.0 Su-57 Felon Loader
// @namespace    local.geofs.su57
// @version      2.0.0
// @description  Lightweight loader (Bespoke-style) that pulls the Sukhoi Su-57 Felon 3D model, aircraft menu entry, and interactive glass cockpit straight from your GitHub repository.
// @match        https://www.geo-fs.com/geofs.php*
// @match        https://*.geo-fs.com/geofs.php*
// @icon         https://www.google.com/s2/favicons?sz=64&domain=geo-fs.com
// @grant        none
// @run-at       document-end
// ==/UserScript==

(function () {
    'use strict';

    // Pulled directly from https://github.com/NotThatDeep123/geofs-su57
    // Tip: jsDelivr caches fast globally; swap to raw.githubusercontent.com while iterating on branches.
    const REPO_BASE = 'https://cdn.jsdelivr.net/gh/NotThatDeep123/geofs-su57@main/';
    // const REPO_BASE = 'https://raw.githubusercontent.com/NotThatDeep123/geofs-su57/main/';

    // Optional overrides passed into src/su57.js
    window.GEOFS_SU57_CONFIG = Object.assign({
        repoBase: REPO_BASE,
        autoEnable: false,       // Pick "Sukhoi Su-57 Felon" from the AIRCRAFT menu
        donorAircraftId: '27',   // 27 = Boeing F/A-18F Super Hornet (7 = F-16, 18 = Su-35)
        cockpitMode: 'full',     // 'full' | 'hud' | 'off' (Alt+Shift+C cycles in cockpit view)
        debug: false
    }, window.GEOFS_SU57_CONFIG || {});

    function loadScript(url) {
        return new Promise((resolve, reject) => {
            const s = document.createElement('script');
            s.src = url;
            s.async = false;
            s.crossOrigin = 'anonymous';
            s.onload = () => resolve(url);
            s.onerror = () => reject(new Error('Failed to load ' + url));
            (document.head || document.documentElement).appendChild(s);
        });
    }

    async function boot() {
        const base = window.GEOFS_SU57_CONFIG.repoBase.replace(/\/?$/, '/');
        const bust = '?v=' + Date.now();
        try {
            const res = await fetch(base + 'manifest.json' + bust, { cache: 'no-store' });
            if (!res.ok) throw new Error('HTTP ' + res.status + ' fetching manifest.json');
            const manifest = await res.json();
            window.GEOFS_SU57_MANIFEST = manifest;
            for (const rel of manifest.scripts || ['src/cockpit.js', 'src/su57.js']) {
                await loadScript(base + rel + '?v=' + encodeURIComponent(manifest.version || '1'));
            }
        } catch (err) {
            console.error('[GeoFS Su-57 Loader]', err);
        }
    }

    boot();
})();
