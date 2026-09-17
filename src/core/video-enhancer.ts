import { getSettings, getEffectsForMode } from '../utils/settings';
import { MVToolsRenderer } from './mvt-lq-renderer';
import { DisRenderer } from './dis-renderer';
import { ANIME4K_APPLIED_ATTR } from '../constants';
import { Dimensions, Anime4KWebExtSettings, EnhancementMode, InterpolationEngine } from '../types';
import { OverlayManager } from './overlay-manager';

/**
 * 视频增强器类，封装Anime4K处理逻辑
 * 负责管理单个视频元素的增强状态、渲染实例和资源清理
 */
export class VideoEnhancer {
  private renderer: MVToolsRenderer | DisRenderer | null = null;
  private activeEngine: InterpolationEngine | null = null;
  private currentModeId: string | null = null;
  private overlay: OverlayManager;
  private button: HTMLButtonElement;
  private resolutionRestartPending = false;
  private showPerformanceOverlay = false;
  private showOverlayOnAnomaly = true;

  private constructor(private video: HTMLVideoElement) {
    this.overlay = OverlayManager.create(this.video);
    this.button = this.overlay.getButton();
    this.initUI();
  }

  /**
   * 创建并初始化一个新的 VideoEnhancer 实例。
   * 这是推荐的实例化方法。
   */
  public static create(video: HTMLVideoElement): VideoEnhancer {
    return new VideoEnhancer(video);
  }

  /**
   * 初始化UI组件和事件监听
   */
  private initUI(): void {
    this.button.onclick = (e) => {
      e.stopPropagation();
      this.toggleEnhancement();
    };
  }

  private fixAttempted = false;

  /**
   * 检查并修复视频的跨域问题。
   * @param isFallback - 是否作为错误后的兜底方案调用
   * @returns {Promise<void>}
   */
  private async fixCrossOrigin(isFallback = false): Promise<void> {
    console.log(`[Anime4KWebExt] Executing cross-origin fix. Is fallback: ${isFallback}`);
    this.fixAttempted = true;
    this.video.crossOrigin = 'anonymous';

    const currentTime = this.video.currentTime;
    const originalSrc = this.video.currentSrc || this.video.src;
    if (!originalSrc) {
      throw new Error('找不到影片來源，無法套用跨網域相容模式。');
    }
    const isPaused = this.video.paused;

    return new Promise<void>((resolve, reject) => {
      const cleanup = () => {
        this.video.oncanplay = null;
        this.video.onerror = null;
      };

      this.video.oncanplay = () => {
        cleanup();
        this.video.currentTime = currentTime;
        if (!isPaused) {
          this.video.play().catch(e => console.warn('[Anime4KWebExt] Autoplay after reload was blocked.', e));
        }
        console.log('[Anime4KWebExt] Video reloaded successfully with crossOrigin attribute.');
        resolve();
      };

      this.video.onerror = (e) => {
        cleanup();
        console.error('[Anime4KWebExt] Failed to reload video after setting crossOrigin.', e);
        reject(new Error('Failed to reload video with cross-origin attribute.'));
      };

      this.video.src = '';
      this.video.src = originalSrc;
      this.video.load();
    });
  }

  /**
   * 切换视频增强的开关状态
   */
  async toggleEnhancement(): Promise<void> {
    if (this.renderer) {
      console.log('[Anime4KWebExt] Disabling video enhancement.');
      this.disableEnhancement();
      return;
    }

    this.setButtonState('loading', '⏳ 啟動 WebGPU 補幀…');
    this.button.disabled = true;
    this.fixAttempted = false; // 重置修复尝试标志

    const settings = await getSettings();
    this.applyOverlaySettings(settings);

    try {
      if (settings.enableCrossOriginFix) {
        // --- 第一道防线：前置检查 ---
        const videoUrl = this.video.currentSrc || this.video.src;
        if (videoUrl && videoUrl.startsWith('http') && !this.video.crossOrigin) {
          try {
            const videoOrigin = new URL(videoUrl).origin;
            if (videoOrigin !== window.location.origin) {
              console.log('[Anime4KWebExt] Proactive check: Cross-origin video detected. Applying fix...');
              await this.fixCrossOrigin();
            }
          } catch (e) {
            console.warn('[Anime4KWebExt] Could not parse video src URL for proactive check.', e);
          }
        }
      }

      // --- Core operation ---
      await this.initRenderer();
      this.video.setAttribute(ANIME4K_APPLIED_ATTR, 'true');
      this.setButtonState('ready', `🔵 ${this.engineLabel(settings.interpolationEngine)} 已就緒`);

    } catch (error) {
      const err = error as Error;
      const isCrossOriginError = err.name === 'SecurityError' && err.message.includes('tainted');

      if (isCrossOriginError && !this.fixAttempted) {
        // --- 第二道防线：错误兜底 ---
        console.warn('[Anime4KWebExt] Fallback: Caught a SecurityError. Attempting to fix and retry...');
        try {
          await this.fixCrossOrigin();
          await this.initRenderer(); // 重试
          this.video.setAttribute(ANIME4K_APPLIED_ATTR, 'true');
          this.setButtonState('ready', `🔵 ${this.engineLabel(settings.interpolationEngine)} 已就緒`);
        } catch (retryError) {
          console.error('[Anime4KWebExt] Enhancer failed even after retry:', retryError);
          this.disableEnhancement();
          this.showErrorModal((retryError as Error).message || chrome.i18n.getMessage('enhanceError'));
        }
      } else if (isCrossOriginError && !settings.enableCrossOriginFix) {
        // --- 用户提示 ---
        console.warn('[Anime4KWebExt] Cross-origin error detected, but fix is disabled. Prompting user.');
        this.disableEnhancement();
        this.showErrorModal(chrome.i18n.getMessage('crossOriginHint') || 'Enhancement failed due to cross-origin restrictions. Please enable Compatibility Mode in the options.', true);
      } else {
        // --- 其他错误 ---
        console.error('[Anime4KWebExt] Failed to initialize enhancer:', err);
        this.disableEnhancement();
        this.showErrorModal(err.message || chrome.i18n.getMessage('enhanceError'));
      }
    } finally {
      this.button.disabled = false;
    }
  }


  /**
   * 初始化渲染器，包括获取设置、加载模块和创建Renderer实例
   */
  private async initRenderer(): Promise<void> {
    // 在初始化渲染器之前，确保元数据已加载
    if (this.video.readyState < 1) { // HAVE_METADATA
      this.button.innerText = chrome.i18n.getMessage('waitingVideoLoad') || '⏳ Waiting for video...';
      await new Promise(resolve => {
        this.video.addEventListener('loadedmetadata', resolve, { once: true });
      });
    }

    if (!navigator.gpu) {
      throw new Error('WebGPU is not supported on this browser.');
    }

    const settings = await getSettings();
    this.applyOverlaySettings(settings);

    const { selectedModeId, enhancementModes, targetResolutionSetting } = settings;
    const selectedMode = enhancementModes.find((m: EnhancementMode) => m.id === selectedModeId) || enhancementModes.find((m: EnhancementMode) => m.isBuiltIn)!;
    this.currentModeId = selectedMode.id;

    const targetDimensions = {
      width: this.video.videoWidth,
      height: this.video.videoHeight,
    };

    const canvas = this.overlay.getCanvas();
    canvas.width = targetDimensions.width;
    canvas.height = targetDimensions.height;

    // 根据模式和档位获取实际效果链
    const effects = getEffectsForMode(selectedMode, settings.performanceTier);

    const RendererClass = settings.interpolationEngine === 'dis' ? DisRenderer : MVToolsRenderer;
    this.renderer = await RendererClass.create({
      video: this.video,
      canvas: canvas,
      effects: effects,
      targetDimensions,
      frameRateMode: settings.interpolationFrameRateMode,
      customFrameRate: settings.customInterpolationFps,
      analysisQuality: settings.motionAnalysisQuality,
      onError: async (error: Error) => {
        console.error('[Anime4KWebExt] Renderer runtime error:', error);
        if (error.message.startsWith('Video resolution changed.')) {
          void this.restartAfterResolutionChange();
          return;
        }
        const isCrossOriginError = error.name === 'SecurityError' && error.message.includes('tainted');

        this.disableEnhancement();
        if (isCrossOriginError && !this.fixAttempted) {
          try {
            await this.fixCrossOrigin(true);
            await this.initRenderer();
            this.video.setAttribute(ANIME4K_APPLIED_ATTR, 'true');
            this.setButtonState('ready', `🔵 ${this.engineLabel(settings.interpolationEngine)} 已就緒`);
            return;
          } catch (retryError) {
            console.error('[MVToolsWebGPU] Cross-origin recovery failed:', retryError);
          }
        }
        this.showErrorModal(
          isCrossOriginError
            ? '此影片伺服器不允許擷取畫面；已恢復原始影片。'
            : chrome.i18n.getMessage('renderError') || 'A rendering error occurred.',
        );
      },
      onFirstFrameRendered: () => {
        this.overlay.showCanvas();
      },
      onProgress: (stage: string | null) => {
        if (stage === null) {
          // 预热完成，恢复按钮文字
          this.setButtonState('ready', `🔵 ${this.engineLabel(settings.interpolationEngine)} 已就緒`);
        } else if (stage.includes('補幀中')) {
          this.setButtonState('active', stage);
          if (this.showOverlayOnAnomaly && this.isSevereDiagnostic(stage)) {
            this.overlay.showTemporarily();
          }
        } else {
          this.setButtonState('loading', stage);
        }
      },
    });
    this.activeEngine = settings.interpolationEngine;

    console.log(`[WebGPUFrameInterpolator] ${this.engineLabel(settings.interpolationEngine)} initialized at ${targetDimensions.width}x${targetDimensions.height}`);
  }

  private async restartAfterResolutionChange(): Promise<void> {
    if (this.resolutionRestartPending) return;
    this.resolutionRestartPending = true;
    this.disableEnhancement();
    this.setButtonState('loading', '⏳ 等待影片解析度穩定…');

    try {
      let dimensions = `${this.video.videoWidth}x${this.video.videoHeight}`;
      for (let attempt = 0; attempt < 3; attempt++) {
        await new Promise(resolve => setTimeout(resolve, 250));
        const current = `${this.video.videoWidth}x${this.video.videoHeight}`;
        if (current === dimensions && this.video.readyState >= this.video.HAVE_METADATA) {
          break;
        }
        dimensions = current;
      }

      if (!this.video.isConnected) return;
      await this.initRenderer();
      this.video.setAttribute(ANIME4K_APPLIED_ATTR, 'true');
      const settings = await getSettings();
      this.setButtonState('ready', `🔵 ${this.engineLabel(settings.interpolationEngine)} 已依新解析度重建`);
    } catch (error) {
      console.error('[MVToolsWebGPU] Failed to rebuild after resolution change:', error);
      this.disableEnhancement();
      this.showErrorModal((error as Error).message);
    } finally {
      this.resolutionRestartPending = false;
    }
  }

  /**
   * 根据新设置更新渲染器。
   * 这比完全重新初始化要高效得多。
   * @param newSettings - 最新的设置对象
   */
  public async updateSettings(newSettings: Anime4KWebExtSettings): Promise<void> {
    this.applyOverlaySettings(newSettings);
    if (!this.renderer) return;

    console.log('[Anime4KWebExt] Updating renderer with new settings...');
    const { selectedModeId, enhancementModes, targetResolutionSetting } = newSettings;
    const selectedMode = enhancementModes.find((m: EnhancementMode) => m.id === selectedModeId) || enhancementModes.find((m: EnhancementMode) => m.isBuiltIn)!;

    const newTargetDimensions = {
      width: this.video.videoWidth,
      height: this.video.videoHeight,
    };

    // 如果目标尺寸变化，更新canvas的大小。这必须在调用渲染器更新之前完成。
    const canvas = this.overlay.getCanvas();
    if (newTargetDimensions.width !== canvas.width || newTargetDimensions.height !== canvas.height) {
      console.log(`[Anime4KWebExt] Target resolution changed, resizing canvas to ${newTargetDimensions.width}x${newTargetDimensions.height}.`);
      canvas.width = newTargetDimensions.width;
      canvas.height = newTargetDimensions.height;
    }

    // 根据模式和档位获取实际效果链
    const effects = getEffectsForMode(selectedMode, newSettings.performanceTier);

    if (this.activeEngine !== newSettings.interpolationEngine ||
        this.renderer.analysisQuality !== newSettings.motionAnalysisQuality) {
      this.releaseWebGPUResources();
      this.setButtonState('loading', `正在切換至 ${this.engineLabel(newSettings.interpolationEngine)}…`);
      await this.initRenderer();
      this.video.setAttribute(ANIME4K_APPLIED_ATTR, 'true');
      return;
    }

    // 调用渲染器统一的配置更新方法，它会智能地处理变更
    this.renderer.updateConfiguration({
      effects: effects,
      targetDimensions: newTargetDimensions,
      frameRateMode: newSettings.interpolationFrameRateMode,
      customFrameRate: newSettings.customInterpolationFps,
    });

    this.currentModeId = selectedMode.id;
    console.log(`[Anime4KWebExt] Renderer updated to mode: ${selectedMode.name}`);
  }

  /**
   * 计算目标渲染尺寸
   */
  private calculateTargetDimensions(videoWidth: number, videoHeight: number, resolutionSetting: string): Dimensions {
    const multipliers: Record<string, number> = { 'x2': 2, 'x4': 4, 'x8': 8 };
    const fixedResolutions: Record<string, Dimensions> = {
      '720p': { width: 1280, height: 720 },
      '1080p': { width: 1920, height: 1080 },
      '2k': { width: 2560, height: 1440 },
      '4k': { width: 3840, height: 2160 },
    };

    if (multipliers[resolutionSetting]) {
      return { width: videoWidth * multipliers[resolutionSetting], height: videoHeight * multipliers[resolutionSetting] };
    } else if (fixedResolutions[resolutionSetting]) {
      return fixedResolutions[resolutionSetting];
    }
    return { width: videoWidth, height: videoHeight };
  }

  /**
   * 获取当前正在使用的模式ID
   */
  public getCurrentModeId(): string | null {
    return this.currentModeId;
  }

  public getVideoElement(): HTMLVideoElement {
    return this.video;
  }

  /**
   * 分离方法
   */
  public detach(): void {
    console.log('[Anime4KWebExt] Detaching enhancer from video.');
    this.overlay.detach();
    // 移除属性，因为此刻它不再“应用”于任何DOM元素
    this.video.removeAttribute(ANIME4K_APPLIED_ATTR);
  }

  /**
   * 重附加方法
   */
  public async reattach(newVideo: HTMLVideoElement): Promise<void> {
    console.log('[Anime4KWebExt] Re-attaching enhancer to new video.');
    this.video = newVideo;
    this.overlay.reattach(newVideo);



    // 更新渲染器
    if (this.renderer) {
      this.renderer.updateVideoSource(newVideo);
      // 重新应用属性
      this.video.setAttribute(ANIME4K_APPLIED_ATTR, 'true');
    } else {
      this.disableEnhancement();
    }
  }

  /**
   * 销毁整个增强器实例（包括UI元素和内部资源）
   */
  public destroy(): void {
    console.log('[Anime4KWebExt] Destroying enhancer instance:', this);
    this.disableEnhancement();
    this.overlay.destroy();
    console.log('[Anime4KWebExt] Enhancer destroyed')
  }

  /**
   * 禁用视频增强效果（释放资源并重置视频状态）
   */
  private disableEnhancement(): void {
    console.log('[Anime4KWebExt] disableEnhancement called. Current renderer:', this.renderer);
    console.log('[Anime4KWebExt] Video opacity before:', this.video.style.opacity);
    this.releaseWebGPUResources();
    this.overlay.hideCanvas();
    console.log('[Anime4KWebExt] Video opacity after hideCanvas:', this.video.style.opacity);
    this.video.removeAttribute(ANIME4K_APPLIED_ATTR);
    this.setButtonState('idle', '✨ WebGPU 補幀');
    this.currentModeId = null;
    this.activeEngine = null;
    console.log('[Anime4KWebExt] disableEnhancement completed.');
  }

  /**
   * 释放WebGPU相关资源
   */
  private releaseWebGPUResources(): void {
    if (this.renderer) {
      console.log('[Debug] Releasing WebGPU resources. Entering release block.');
      try {
        this.renderer.destroy();
        console.log('[Debug] renderer.destroy() completed.');
      } catch (e) {
        console.error('[Debug] Error caught during renderer.destroy():', e);
      } finally {
        this.renderer = null;
        console.log('[Debug] renderer set to null.');
      }
    }
  }

  /**
   * 显示错误提示框
   */
  private showErrorModal(message: string, showOptionsLink = false): void {
    this.setButtonState('error', '⚠️ WebGPU 補幀失敗');
    const notification = document.createElement('div');
    Object.assign(notification.style, {
      position: 'fixed', top: '20px', right: '20px',
      backgroundColor: '#333', color: '#fff', padding: '15px 20px',
      borderRadius: '4px', boxShadow: '0 2px 10px rgba(0,0,0,0.2)',
      zIndex: '10000', maxWidth: '350px', fontFamily: 'Arial, sans-serif',
      fontSize: '14px', lineHeight: '1.5'
    });

    const messageNode = document.createElement('p');
    messageNode.textContent = `[Anime4K WebExtension] ${message}`;
    messageNode.style.margin = '0';
    notification.appendChild(messageNode);

    if (showOptionsLink) {
      const link = document.createElement('a');
      link.textContent = chrome.i18n.getMessage('goToOptions') || 'Go to Options';
      link.href = '#';
      link.style.color = '#8ab4f8';
      link.style.marginTop = '8px';
      link.style.display = 'block';
      link.onclick = (e) => {
        e.preventDefault();
        chrome.runtime.sendMessage({ type: 'OPEN_OPTIONS_PAGE' });
      };
      notification.appendChild(link);
    }

    document.body.appendChild(notification);

    setTimeout(() => notification.remove(), 8000);
  }

  private setButtonState(
    state: 'idle' | 'loading' | 'ready' | 'active' | 'error',
    label: string,
  ): void {
    this.button.dataset.state = state;
    this.button.innerText = label;
    if (state === 'loading' || state === 'ready' || state === 'idle') {
      this.overlay.showTemporarily();
    } else if (state === 'error' && this.showOverlayOnAnomaly) {
      this.overlay.showTemporarily(8000);
    }
  }

  private applyOverlaySettings(settings: Anime4KWebExtSettings): void {
    this.showPerformanceOverlay = settings.showPerformanceOverlay;
    this.showOverlayOnAnomaly = settings.showOverlayOnAnomaly;
    this.overlay.setPerformanceOverlayVisible(this.showPerformanceOverlay);
  }

  private isSevereDiagnostic(stage: string): boolean {
    const fps = Number(stage.match(/·\s*(\d+) FPS/)?.[1] ?? 0);
    const target = Number(stage.match(/target\s+(\d+)/)?.[1] ?? 0);
    const skipped = Number(stage.match(/skip\s+(\d+)/)?.[1] ?? 0);
    return skipped >= 3 || (target > 0 && fps > 0 && fps < target * 0.7);
  }

  private engineLabel(engine: InterpolationEngine): string {
    return engine === 'dis' ? 'DIS Alpha' : 'MVT_LQ';
  }
}
