/* GeoFS 4.0 Su-57 Felon — Aircraft Menu Integration & GLB Loader (pulled from GitHub repo) */
(function () {
    'use strict';

    if (window.geofsSu57 && window.geofsSu57.__installed) {
        window.geofsSu57.injectMenuEntry();
        return;
    }

    const manifest = window.GEOFS_SU57_MANIFEST || {};
    const userCfg = window.GEOFS_SU57_CONFIG || {};
    const repoBase = String(userCfg.repoBase || '').replace(/\/?$/, '/');

    const CONFIG = Object.assign({
        repoBase,
        menuId: String(manifest.menuId || '57057'),
        menuName: manifest.name || 'Sukhoi Su-57 Felon',
        donorAircraftId: String(manifest.donorAircraftId || '27'), // 27 = Boeing F/A-18F Super Hornet
        modelUrl: userCfg.modelUrl || (repoBase + (manifest.model || 'models/su57_felon.glb')),
        thumbUrl: userCfg.thumbUrl || (repoBase + (manifest.thumbnail || 'models/su57_thumb.png')),
        autoEnable: false,
        hideInCockpit: true,
        enableCockpitUI: true,
        scale: 1.0,
        zOffset: 0.0,
        yOffset: 0.0,
        xOffset: 0.0,
        yawOffsetDeg: 0,
        showToggleButton: true,
        showButtonOnlyWhenActive: true,
        toggleHotkey: true,
        debug: false
    }, userCfg);

    const BUTTON_ID = 'geofs-su57-btn';
    const PANEL_ID = 'geofs-su57-panel';
    const TOAST_ID = 'geofs-su57-toast';

    let enabled = CONFIG.autoEnable;
    let loading = false;
    let loaded = false;
    let su57Model = null;
    let autoYawFixDeg = 0;
    let preRenderHandle = null;
    let hiddenModels = new Set();
    let toastTimer = null;
    let lastDonorId = null;
    let changePatched = false;
    let lastNonSu57Id = null;

    function log(...args) {
        if (CONFIG.debug) console.log('[GeoFS Su-57]', ...args);
    }

    function showToast(msg) {
        if (window.ui && window.ui.notification && typeof window.ui.notification.show === 'function') {
            try { window.ui.notification.show(msg); return; } catch (_) {}
        }
        const parent = document.body || document.documentElement;
        if (!parent) return;
        let el = document.getElementById(TOAST_ID);
        if (!el) {
            el = document.createElement('div');
            el.id = TOAST_ID;
            el.style.cssText = [
                'position:fixed', 'top:20px', 'left:50%', 'transform:translateX(-50%)',
                'z-index:99999', 'padding:8px 16px', 'border-radius:6px',
                'background:rgba(16,24,34,0.92)', 'color:#e8f1f8',
                'font:600 13px/1.3 system-ui,-apple-system,sans-serif',
                'box-shadow:0 4px 14px rgba(0,0,0,0.4)', 'pointer-events:none',
                'transition:opacity 0.2s ease'
            ].join(';');
            parent.appendChild(el);
        }
        el.textContent = msg;
        el.style.opacity = '1';
        clearTimeout(toastTimer);
        toastTimer = setTimeout(() => { el.style.opacity = '0'; }, 2400);
    }

    function registerAircraftListEntry() {
        const geofs = window.geofs;
        if (!geofs) return false;
        if (!geofs.aircraftList) geofs.aircraftList = {};
        geofs.aircraftList[CONFIG.menuId] = {
            name: CONFIG.menuName,
            fullName: CONFIG.menuName,
            path: '',
            local: false,
            isPremium: false,
            isCustomAddon: true
        };
        return true;
    }

    function injectMenuEntry() {
        registerAircraftListEntry();
        const list = document.querySelector('ul.geofs-aircraft-list');
        if (!list) return false;
        if (list.querySelector(`li[data-aircraft="${CONFIG.menuId}"]`)) return true;

        const li = document.createElement('li');
        li.setAttribute('data-aircraft', CONFIG.menuId);
        li.title = 'Custom addon — GitHub-hosted Su-57 Felon + live glass cockpit';

        const img = document.createElement('img');
        img.src = CONFIG.thumbUrl;
        img.alt = CONFIG.menuName;
        img.style.objectFit = 'cover';

        li.appendChild(img);
        li.appendChild(document.createTextNode(CONFIG.menuName));

        const su35 = list.querySelector('li[data-aircraft="18"]');
        if (su35 && su35.parentNode === list) {
            list.insertBefore(li, su35.nextSibling);
        } else {
            const first = list.querySelector('li.geofs-list-collapsible-item');
            if (first && first.parentNode === list) {
                list.insertBefore(li, first.nextSibling);
            } else {
                list.appendChild(li);
            }
        }
        log('Injected Su-57 Felon entry into ul.geofs-aircraft-list');
        return true;
    }

    function patchAircraftChange() {
        const geofs = window.geofs;
        if (changePatched || !geofs || !geofs.aircraft || !geofs.aircraft.Aircraft || !geofs.aircraft.Aircraft.prototype) {
            return false;
        }
        const proto = geofs.aircraft.Aircraft.prototype;
        if (typeof proto.change !== 'function') return false;

        const origChange = proto.change;
        proto.change = function (id, livery, coords, callback) {
            const idStr = id == null ? '' : String(id);
            registerAircraftListEntry();

            if (idStr === CONFIG.menuId) {
                if (this.id && String(this.id) !== CONFIG.menuId) {
                    lastNonSu57Id = String(this.id);
                }
                enabled = true;
                lastDonorId = null;
                ensureModelLoaded().then(() => {
                    setDonorVisibility(false);
                    updateModelTransform();
                    updateButtonUI();
                });
                const res = origChange.call(this, CONFIG.donorAircraftId, null, coords, callback);
                if (res && typeof res.then === 'function') {
                    res.then(() => {
                        if (enabled && this.aircraftRecord) {
                            this.aircraftRecord.name = CONFIG.menuName;
                        }
                        if (enabled) {
                            setDonorVisibility(false);
                            updateModelTransform();
                            updateButtonUI();
                        }
                    }).catch(() => {});
                }
                showToast(`Loading ${CONFIG.menuName}...`);
                updateButtonUI();
                return res;
            }

            if (enabled) {
                disable(false);
            }
            if (idStr) lastNonSu57Id = idStr;
            return origChange.call(this, id, livery, coords, callback);
        };

        changePatched = true;
        return true;
    }

    function detectYawFixDegrees(model) {
        try {
            const Cesium = window.Cesium;
            const sg = model && model._sceneGraph;
            const corr = (sg && sg.axisCorrectionMatrix) || (Cesium && Cesium.Axis && Cesium.Axis.Y_UP_TO_Z_UP);
            if (!Cesium || !corr) return 0;
            const gltfNose = new Cesium.Cartesian3(0, 0, -1);
            const localNose = Cesium.Matrix4.multiplyByPointAsVector(corr, gltfNose, new Cesium.Cartesian3());
            const angleRad = Math.atan2(localNose.x, localNose.y);
            return -Math.round(angleRad * (180 / Math.PI));
        } catch (_) {
            return 0;
        }
    }

    function setPrimitiveShow(prim, show) {
        if (!prim || prim === su57Model) return false;
        let touched = false;
        try {
            if (prim.entity) {
                if (prim.entity.show !== show) {
                    prim.entity.show = show;
                    touched = true;
                }
            }
            if ('show' in prim && prim.show !== show) {
                prim.show = show;
                touched = true;
            }
            if (!show && !prim.entity && prim.show !== false) {
                prim.show = false;
                touched = true;
            }
            if (!show) hiddenModels.add(prim);
        } catch (_) {}
        return touched;
    }

    function setDonorVisibility(show) {
        const ac = window.geofs && window.geofs.aircraft && window.geofs.aircraft.instance;
        if (!ac) return;

        // 1. Hide/show primitives in ac.models (may be undefined entries for async glTF 2.0 loads!)
        if (Array.isArray(ac.models)) {
            for (const m of ac.models) {
                setPrimitiveShow(m, show);
            }
        }

        // 2. Walk ALL ac.parts (catches async-loaded geofs.api.Model._model primitives, gear,
        //    afterburners, liveries, cockpit parts, and parts animated by justhide!)
        if (ac.parts && typeof ac.parts === 'object') {
            for (const part of Object.values(ac.parts)) {
                if (!part) continue;
                const mWrap = part['3dmodel'];
                if (mWrap) {
                    if (mWrap._model) {
                        setPrimitiveShow(mWrap._model, show);
                    }
                    if (typeof mWrap.setVisibility === 'function') {
                        try { mWrap.setVisibility(show); } catch (_) {}
                    }
                    if (mWrap._model && window.geofs && window.geofs.api && typeof window.geofs.api.setModelVisibility === 'function') {
                        try { window.geofs.api.setModelVisibility(mWrap._model, show); } catch (_) {}
                    }
                }
                const obj = part.object3d;
                if (obj && obj.model && obj.model !== su57Model) {
                    if (obj.model._model) {
                        setPrimitiveShow(obj.model._model, show);
                    } else {
                        setPrimitiveShow(obj.model, show);
                    }
                    if (typeof obj.model.setVisibility === 'function') {
                        try { obj.model.setVisibility(show); } catch (_) {}
                    }
                }
            }
        }

        // 3. Also silence donor aircraft lights/afterburner heat blur if exposed
        if (!show && Array.isArray(ac.lights)) {
            for (const l of ac.lights) {
                if (l && l.primitive) setPrimitiveShow(l.primitive, false);
                if (l && l.pointLight) setPrimitiveShow(l.pointLight, false);
            }
        }

        if (show) {
            restoreAllHiddenModels();
        }
    }

    function restoreAllHiddenModels() {
        for (const m of hiddenModels) {
            try {
                if (m.entity) m.entity.show = true;
                else m.show = true;
            } catch (_) {}
        }
        hiddenModels.clear();
    }

    function isCockpitView() {
        const cam = window.geofs && window.geofs.camera;
        return Boolean(cam && cam.currentModeName === 'cockpit');
    }

    function setCockpitOverlay(show) {
        if (window.geofsSu57Cockpit && typeof window.geofsSu57Cockpit.setVisible === 'function') {
            window.geofsSu57Cockpit.setVisible(Boolean(CONFIG.enableCockpitUI && show));
        }
    }

    function getAircraftPose() {
        const ac = window.geofs && window.geofs.aircraft && window.geofs.aircraft.instance;
        if (!ac) return null;
        const lla = ac.llaLocation;
        const htr = (ac.object3d && ac.object3d.htr) || ac.htr;
        if (!lla || !htr || lla.length < 3 || htr.length < 3) return null;
        return { ac, lla, htr };
    }

    function offsetLLA(lla, htr, dx, dy, dz) {
        if (dx === 0 && dy === 0 && dz === 0) return lla;
        const Cesium = window.Cesium;
        if (Cesium) {
            const hRad = htr[0] * (Math.PI / 180);
            const pRad = htr[1] * (Math.PI / 180);
            const rRad = htr[2] * (Math.PI / 180);
            const mat = Cesium.Transforms.headingPitchRollToFixedFrame(
                Cesium.Cartesian3.fromDegrees(lla[1], lla[0], lla[2]),
                new Cesium.HeadingPitchRoll(-hRad, pRad, rRad)
            );
            const world = Cesium.Matrix4.multiplyByPoint(mat, new Cesium.Cartesian3(dx, dy, dz), new Cesium.Cartesian3());
            const cart = Cesium.Cartographic.fromCartesian(world);
            if (cart) {
                return [Cesium.Math.toDegrees(cart.latitude), Cesium.Math.toDegrees(cart.longitude), cart.height];
            }
        }
        return [lla[0], lla[1], lla[2] + dz];
    }

    function updateModelTransform() {
        if (!su57Model || !loaded) return;
        const pose = getAircraftPose();
        if (!pose) {
            su57Model.show = false;
            setCockpitOverlay(false);
            return;
        }
        const { ac, lla, htr } = pose;

        if (!enabled) {
            su57Model.show = false;
            setCockpitOverlay(false);
            if (hiddenModels.size > 0) restoreAllHiddenModels();
            return;
        }

        if (ac.id !== lastDonorId) lastDonorId = ac.id;
        setDonorVisibility(false);

        const inCockpit = isCockpitView();
        setCockpitOverlay(inCockpit);

        if (CONFIG.hideInCockpit && inCockpit) {
            su57Model.show = false;
            return;
        }

        su57Model.show = true;
        const targetLLA = offsetLLA(lla, htr, CONFIG.xOffset, CONFIG.yOffset, CONFIG.zOffset);
        const h = htr[0] + autoYawFixDeg + CONFIG.yawOffsetDeg;
        const s = CONFIG.scale;

        const api = window.geofs && window.geofs.api;
        if (api && typeof api.setModelPositionOrientationAndScale === 'function') {
            api.setModelPositionOrientationAndScale(su57Model, targetLLA, [h, htr[1], htr[2]], [s, s, s]);
        } else if (window.Cesium && window.geofs && typeof window.geofs.headingPitchRollScaleToFixedFrame === 'function') {
            const d2r = Math.PI / 180;
            const pos = window.Cesium.Cartesian3.fromDegrees(targetLLA[1], targetLLA[0], targetLLA[2]);
            su57Model.modelMatrix = window.geofs.headingPitchRollScaleToFixedFrame(
                pos, h * d2r, htr[1] * d2r, htr[2] * d2r, [s, s, s]
            );
        }
    }

    async function ensureModelLoaded() {
        if (loaded && su57Model) return su57Model;
        if (loading) return null;
        const geofs = window.geofs;
        const Cesium = window.Cesium;
        if (!geofs || !geofs.api || !geofs.api.viewer || !Cesium) return null;

        loading = true;
        try {
            const opts = {
                url: CONFIG.modelUrl,
                shadows: typeof window.SHADOWS_ALL !== 'undefined' ? window.SHADOWS_ALL : Cesium.ShadowMode.ENABLED,
                backFaceCulling: false,
                incrementallyLoadTextures: false,
                upAxis: Cesium.Axis.Y,
                forwardAxis: Cesium.Axis.Z,
                environmentMapOptions: {
                    enabled: !!geofs.PBRshadersOn,
                    mipmapLevels: 7,
                    gamma: 1,
                    brightness: 1,
                    saturation: 1,
                    atmosphereScatteringIntensity: 2,
                    groundColor: Cesium.Color.fromCssColorString('#768d8b'),
                    groundAlbedo: 0.31,
                    maximumPositionEpsilon: 2e4,
                    maximumSecondsDifference: 300
                }
            };

            const model = typeof Cesium.Model.fromGltfAsync === 'function'
                ? await Cesium.Model.fromGltfAsync(opts)
                : Cesium.Model.fromGltf(opts);
            if (!model) throw new Error('Cesium Model loader returned null');

            geofs.api.viewer.scene.primitives.add(model);
            su57Model = model;
            loaded = true;

            if (model.ready) {
                autoYawFixDeg = detectYawFixDegrees(model);
            } else if (model.readyEvent && typeof model.readyEvent.addEventListener === 'function') {
                model.readyEvent.addEventListener(() => {
                    autoYawFixDeg = detectYawFixDegrees(model);
                    updateModelTransform();
                });
            }

            if (!preRenderHandle) {
                preRenderHandle = geofs.api.viewer.scene.preRender.addEventListener(updateModelTransform);
            }
            updateModelTransform();
            updateButtonUI();
            return model;
        } catch (err) {
            console.error('[GeoFS Su-57] Failed to load remote GLB:', CONFIG.modelUrl, err);
            showToast('Su-57 GLB failed to load — check repoBase URL');
            return null;
        } finally {
            loading = false;
        }
    }

    function selectSu57() {
        const ac = window.geofs && window.geofs.aircraft && window.geofs.aircraft.instance;
        if (ac && typeof ac.change === 'function') ac.change(CONFIG.menuId);
        else enable(true);
    }

    function enable(notify = true) {
        enabled = true;
        ensureModelLoaded().then(() => {
            setDonorVisibility(false);
            updateModelTransform();
            updateButtonUI();
            if (notify) showToast(`${CONFIG.menuName} active (Alt+Shift+5 to toggle)`);
        });
    }

    function disable(notify = true) {
        enabled = false;
        if (su57Model) su57Model.show = false;
        setCockpitOverlay(false);
        const panel = document.getElementById(PANEL_ID);
        if (panel) panel.style.display = 'none';
        restoreAllHiddenModels();
        updateButtonUI();
        if (notify) showToast('Su-57 hidden — default aircraft restored');
    }

    function toggle() {
        if (enabled) disable(true);
        else selectSu57();
    }

    function rotate90() {
        CONFIG.yawOffsetDeg = (CONFIG.yawOffsetDeg + 90) % 360;
        updateModelTransform();
        showToast(`Su-57 yaw offset: ${CONFIG.yawOffsetDeg}°`);
    }

    function updateButtonUI() {
        const btn = document.getElementById(BUTTON_ID);
        if (!btn) return;
        if (CONFIG.showButtonOnlyWhenActive && !enabled) {
            btn.style.display = 'none';
            return;
        }
        btn.style.display = 'block';
        btn.style.background = enabled ? 'rgba(38, 72, 108, 0.92)' : 'rgba(20, 26, 34, 0.78)';
        btn.style.borderColor = enabled ? '#7fb4e6' : 'rgba(255,255,255,0.22)';
        btn.textContent = enabled ? 'SU-57: ON' : 'SU-57: OFF';
    }

    function createUI() {
        if (!CONFIG.showToggleButton || document.getElementById(BUTTON_ID)) return;
        const parent = document.body || document.documentElement;
        if (!parent) return;

        const btn = document.createElement('button');
        btn.id = BUTTON_ID;
        btn.type = 'button';
        btn.title = 'Toggle Su-57 Felon (Alt+Shift+5). Right-click for quick controls.';
        btn.style.cssText = [
            'position:fixed', 'top:12px', 'right:12px', 'z-index:9999',
            'padding:5px 11px', 'border-radius:6px', 'border:1px solid rgba(255,255,255,0.25)',
            'background:rgba(20,26,34,0.8)', 'color:#edf4fa',
            'font:700 11px/1.2 system-ui,-apple-system,sans-serif', 'letter-spacing:0.6px',
            'cursor:pointer', 'box-shadow:0 2px 8px rgba(0,0,0,0.35)', 'user-select:none'
        ].join(';');
        btn.addEventListener('click', toggle);

        btn.addEventListener('contextmenu', (e) => {
            e.preventDefault();
            let panel = document.getElementById(PANEL_ID);
            if (panel) {
                panel.style.display = panel.style.display === 'none' ? 'flex' : 'none';
                return;
            }
            panel = document.createElement('div');
            panel.id = PANEL_ID;
            panel.style.cssText = [
                'position:fixed', 'top:42px', 'right:12px', 'z-index:9999',
                'display:flex', 'flex-direction:column', 'gap:6px', 'padding:10px',
                'border-radius:8px', 'border:1px solid rgba(255,255,255,0.18)',
                'background:rgba(16,22,30,0.92)', 'color:#e8f1f8',
                'font:500 12px/1.3 system-ui,-apple-system,sans-serif',
                'box-shadow:0 6px 18px rgba(0,0,0,0.45)', 'min-width:186px'
            ].join(';');

            const mkBtn = (label, fn) => {
                const b = document.createElement('button');
                b.type = 'button';
                b.textContent = label;
                b.style.cssText = [
                    'padding:5px 8px', 'border-radius:5px', 'border:1px solid rgba(255,255,255,0.2)',
                    'background:rgba(46,62,82,0.85)', 'color:#fff', 'cursor:pointer', 'font:600 11px system-ui,sans-serif'
                ].join(';');
                b.addEventListener('click', fn);
                return b;
            };

            const title = document.createElement('div');
            title.textContent = 'Su-57 Felon Controls';
            title.style.cssText = 'font-weight:700;font-size:12px;opacity:0.9;margin-bottom:2px;';

            panel.appendChild(title);
            panel.appendChild(mkBtn('Cycle Cockpit Mode', () => {
                if (window.geofsSu57Cockpit) window.geofsSu57Cockpit.cycleMode();
            }));
            panel.appendChild(mkBtn('Rotate +90° (Yaw Fix)', rotate90));
            panel.appendChild(mkBtn('Height +0.5m', () => { CONFIG.zOffset += 0.5; showToast(`zOffset: ${CONFIG.zOffset.toFixed(1)}m`); }));
            panel.appendChild(mkBtn('Height -0.5m', () => { CONFIG.zOffset -= 0.5; showToast(`zOffset: ${CONFIG.zOffset.toFixed(1)}m`); }));
            panel.appendChild(mkBtn('Scale +0.1', () => { CONFIG.scale = +(CONFIG.scale + 0.1).toFixed(2); showToast(`scale: ${CONFIG.scale}`); }));
            panel.appendChild(mkBtn('Scale -0.1', () => { CONFIG.scale = Math.max(0.2, +(CONFIG.scale - 0.1).toFixed(2)); showToast(`scale: ${CONFIG.scale}`); }));
            panel.appendChild(mkBtn('Return to Donor Jet', () => disable(true)));
            panel.appendChild(mkBtn('Close Panel', () => { panel.style.display = 'none'; }));
            parent.appendChild(panel);
        });

        parent.appendChild(btn);
        updateButtonUI();
    }

    window.addEventListener('keydown', (e) => {
        if (!CONFIG.toggleHotkey) return;
        if (!e.altKey || !e.shiftKey || e.ctrlKey || e.metaKey) return;
        if (e.code !== 'Digit5' && e.key !== '5' && e.key !== '%') return;
        const t = e.target;
        if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable)) return;
        e.preventDefault();
        toggle();
    }, true);

    window.geofsSu57 = {
        __installed: true,
        config: CONFIG,
        select: selectSu57,
        enable: () => enable(true),
        disable: () => disable(true),
        toggle,
        rotate90,
        injectMenuEntry,
        status: () => ({
            enabled,
            loaded,
            modelUrl: CONFIG.modelUrl,
            autoYawFixDeg,
            yawOffsetDeg: CONFIG.yawOffsetDeg,
            scale: CONFIG.scale,
            zOffset: CONFIG.zOffset,
            donorAircraftId: CONFIG.donorAircraftId,
            activeAircraftId: window.geofs && window.geofs.aircraft && window.geofs.aircraft.instance ? window.geofs.aircraft.instance.id : null,
            lastNonSu57Id,
            menuEntryPresent: Boolean(document.querySelector(`ul.geofs-aircraft-list li[data-aircraft="${CONFIG.menuId}"]`)),
            cockpit: window.geofsSu57Cockpit ? window.geofsSu57Cockpit.status() : null
        })
    };

    const startMs = Date.now();
    function waitForGeoFS() {
        const menuOk = injectMenuEntry();
        const patchOk = patchAircraftChange();
        const sceneOk = Boolean(
            window.geofs && window.geofs.api && window.geofs.api.viewer &&
            window.geofs.aircraft && window.geofs.aircraft.instance && window.Cesium
        );
        if (menuOk && patchOk && sceneOk) {
            createUI();
            if (enabled) enable(false);
            return;
        }
        if (Date.now() - startMs < 45000) setTimeout(waitForGeoFS, 250);
        else log('Timed out waiting for GeoFS:', { menuOk, patchOk, sceneOk });
    }

    waitForGeoFS();
})();
