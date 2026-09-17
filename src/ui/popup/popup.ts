import './popup.css';
import { getSyncedSettings, saveSyncedSettings } from '../../utils/settings';
import type { InterpolationEngine, InterpolationFrameRateMode, MotionAnalysisQuality } from '../../types';

const ENGINE_HINTS: Record<InterpolationEngine, string> = {
  'mvt-lq': '目前的穩定引擎，使用區塊運動估計。',
  dis: '實驗性 Dense Inverse Search；切換後會重新建立 WebGPU 管線。',
};

const FRAME_RATE_HINTS: Record<InterpolationFrameRateMode, string> = {
  auto: '跟隨瀏覽器實際呈現速度，適合高更新率螢幕。',
  x2: '只補成來源的兩倍；24 FPS 會輸出約 48 FPS。',
  '60': '適合一般 60 Hz 螢幕。',
  '120': '適合 120 Hz 以上螢幕，GPU 負載較高。',
  custom: '可指定 24–240 FPS；實際輸出不會超過螢幕更新率。',
};

async function notifyActiveTab(): Promise<void> {
  chrome.runtime.sendMessage({ type: 'SETTINGS_UPDATED' }).catch(() => undefined);
  const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
  const tabId = tabs[0]?.id;
  if (tabId !== undefined) {
    await chrome.tabs.sendMessage(tabId, { type: 'SETTINGS_UPDATED' }).catch(() => undefined);
  }
}

document.addEventListener('DOMContentLoaded', async () => {
  const version = document.getElementById('version');
  const interpolationEngine = document.getElementById('interpolation-engine') as HTMLSelectElement;
  const frameRateMode = document.getElementById('frame-rate-mode') as HTMLSelectElement;
  const customFpsRow = document.getElementById('custom-fps-row') as HTMLElement;
  const customFps = document.getElementById('custom-fps') as HTMLInputElement;
  const analysisQuality = document.getElementById('analysis-quality') as HTMLSelectElement;
  const showPerformanceOverlay = document.getElementById('show-performance-overlay') as HTMLInputElement;
  const showOverlayOnAnomaly = document.getElementById('show-overlay-on-anomaly') as HTMLInputElement;
  const hint = document.getElementById('setting-hint') as HTMLElement;
  const saveStatus = document.getElementById('save-status') as HTMLElement;

  if (version) version.textContent = chrome.runtime.getManifest().version;

  const settings = await getSyncedSettings();
  interpolationEngine.value = settings.interpolationEngine;
  frameRateMode.value = settings.interpolationFrameRateMode;
  customFps.value = String(settings.customInterpolationFps);
  analysisQuality.value = settings.motionAnalysisQuality;
  showPerformanceOverlay.checked = settings.showPerformanceOverlay;
  showOverlayOnAnomaly.checked = settings.showOverlayOnAnomaly;

  const refreshUi = () => {
    const mode = frameRateMode.value as InterpolationFrameRateMode;
    customFpsRow.hidden = mode !== 'custom';
    hint.textContent = `${ENGINE_HINTS[interpolationEngine.value as InterpolationEngine]} ${FRAME_RATE_HINTS[mode]}`;
  };

  const save = async () => {
    const mode = frameRateMode.value as InterpolationFrameRateMode;
    const quality = analysisQuality.value as MotionAnalysisQuality;
    const fps = Math.max(24, Math.min(240, Number(customFps.value) || 60));
    customFps.value = String(fps);
    saveStatus.textContent = '儲存中…';
    try {
      await saveSyncedSettings({
        interpolationEngine: interpolationEngine.value as InterpolationEngine,
        interpolationFrameRateMode: mode,
        customInterpolationFps: fps,
        motionAnalysisQuality: quality,
        showPerformanceOverlay: showPerformanceOverlay.checked,
        showOverlayOnAnomaly: showOverlayOnAnomaly.checked,
      });
      await notifyActiveTab();
      saveStatus.textContent = quality === 'exact' ? '已套用；精確模式會重新建立補幀管線。' : '設定已套用。';
    } catch (error) {
      console.error('[MVToolsWebGPU] Failed to save popup settings:', error);
      saveStatus.textContent = '設定儲存失敗。';
    }
  };

  frameRateMode.addEventListener('change', () => {
    refreshUi();
    void save();
  });
  interpolationEngine.addEventListener('change', () => {
    refreshUi();
    void save();
  });
  analysisQuality.addEventListener('change', () => void save());
  showPerformanceOverlay.addEventListener('change', () => void save());
  showOverlayOnAnomaly.addEventListener('change', () => void save());
  customFps.addEventListener('change', () => void save());
  refreshUi();
});
