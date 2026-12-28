import React, { useCallback, useEffect, useId, useRef, useState } from 'react';
import {
  AlertTriangle,
  Check,
  Copy,
  FolderOpen,
  FolderPlus,
  RefreshCw,
  RotateCcw,
  SlidersHorizontal,
  Trash2,
  X,
} from 'lucide-react';
import { api, hasNativeDirectoryPicker, pickNativeDirectory } from '../api';
import type { DiagnosticsResponse, HealthResponse, WatchedRoot } from '../types';

interface RootsDialogProps {
  open: boolean;
  roots: WatchedRoot[];
  health: HealthResponse | null;
  onClose: () => void;
  onAddRoot: (absPath: string) => Promise<void>;
  onDeleteRoot: (rootId: number) => Promise<void>;
  onRescan: (rootId?: number) => Promise<void>;
  onModelSwitched?: () => Promise<void>;
}

export const RootsDialog: React.FC<RootsDialogProps> = ({
  open,
  roots,
  health,
  onClose,
  onAddRoot,
  onDeleteRoot,
  onRescan,
  onModelSwitched,
}) => {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const titleId = useId();
  const inputId = useId();
  const [activeTab, setActiveTab] = useState<'roots' | 'advanced'>('roots');
  const [pathInput, setPathInput] = useState('');
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [diag, setDiag] = useState<DiagnosticsResponse | null>(null);
  const [switchingModel, setSwitchingModel] = useState<string | null>(null);
  const [retryingId, setRetryingId] = useState<number | null>(null);
  const [visionSaving, setVisionSaving] = useState(false);
  const nativePicker = hasNativeDirectoryPicker();

  const loadDiagnostics = useCallback(async () => {
    try {
      const data = await api.getDiagnostics();
      setDiag(data);
    } catch {
      // ignore transient error
    }
  }, []);

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (open && !dlg.open) {
      dlg.showModal();
      setErr(null);
      setNotice(null);
      void loadDiagnostics();
    } else if (!open && dlg.open) {
      dlg.close();
    }
  }, [open, loadDiagnostics]);

  // Light-dismiss fallback for browsers without <dialog closedby="any">
  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg || 'closedBy' in HTMLDialogElement.prototype) return;
    const outside = (e: PointerEvent) => {
      const r = dlg.getBoundingClientRect();
      return (
        e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom
      );
    };
    let pressedOutside = false;
    const onDown = (e: PointerEvent) => {
      pressedOutside = outside(e);
    };
    const onUp = (e: PointerEvent) => {
      if (pressedOutside && outside(e)) dlg.close();
    };
    dlg.addEventListener('pointerdown', onDown);
    dlg.addEventListener('pointerup', onUp);
    return () => {
      dlg.removeEventListener('pointerdown', onDown);
      dlg.removeEventListener('pointerup', onUp);
    };
  }, []);

  const addFolderAndScan = async (absPath: string) => {
    const trimmed = absPath.trim();
    if (!trimmed) return;
    setBusy(true);
    setErr(null);
    setNotice(null);
    try {
      await onAddRoot(trimmed);
      setPathInput('');
      setNotice('已添加文件夹，正在后台整理资料…');
    } catch (error) {
      setErr(error instanceof Error ? error.message : '无法添加该文件夹，请检查路径是否存在');
    } finally {
      setBusy(false);
    }
  };

  const handleNativePickAndAdd = async () => {
    const picked = await pickNativeDirectory();
    if (picked) {
      await addFolderAndScan(picked);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    await addFolderAndScan(pathInput);
  };

  const handleSwitchModel = async (modelId: string) => {
    setSwitchingModel(modelId);
    setErr(null);
    setNotice(null);
    try {
      await api.switchModel(modelId, true);
      setNotice(`已切换至 ${modelId}，后台正在按新模型重新整理资料…`);
      await loadDiagnostics();
      if (onModelSwitched) await onModelSwitched();
    } catch (error) {
      setErr(error instanceof Error ? error.message : '切换模型失败');
    } finally {
      setSwitchingModel(null);
    }
  };

  const handleRetryDoc = async (docId: number) => {
    setRetryingId(docId);
    setErr(null);
    try {
      await api.retryDocument(docId);
      await loadDiagnostics();
      if (onModelSwitched) await onModelSwitched();
    } catch (error) {
      setErr(error instanceof Error ? error.message : '重试失败');
    } finally {
      setRetryingId(null);
    }
  };

  const handleToggleVision = async (nextEnabled: boolean) => {
    setVisionSaving(true);
    setErr(null);
    try {
      const cur = diag?.vision;
      const model =
        cur?.ollama_probe.models?.[0] || cur?.vision_model || 'qwen2.5vl:3b';
      await api.updateVisionSettings({
        enabled: nextEnabled,
        ollama_url: cur?.ollama_url || 'http://127.0.0.1:11434',
        vision_model: model,
        reindex_images: nextEnabled,
      });
      setNotice(
        nextEnabled
          ? `已开启本地视觉理解（${model}），正在为无字图片补充语义描述…`
          : '已关闭本地 VLM 视觉理解，保留轻量图片特征检索。'
      );
      await loadDiagnostics();
      if (onModelSwitched) await onModelSwitched();
    } catch (error) {
      setErr(error instanceof Error ? error.message : '保存视觉设置失败');
    } finally {
      setVisionSaving(false);
    }
  };

  const failedCount = diag?.failed_documents.length ?? health?.stats.failed_documents ?? 0;

  return (
    <dialog
      ref={dialogRef}
      className="roots-dialog"
      aria-labelledby={titleId}
      {...({ closedby: 'any' } as Record<string, string>)}
      onClose={() => {
        if (dialogRef.current) dialogRef.current.returnValue = '';
        onClose();
      }}
    >
      <div className="dialog-header">
        <h1 id={titleId} className="dialog-title">
          搜索范围与设置
        </h1>
        <button
          type="button"
          className="icon-btn"
          aria-label="关闭窗口"
          onClick={() => dialogRef.current?.close()}
        >
          <X size={18} />
        </button>
      </div>

      <div className="dialog-tabs" role="tablist">
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'roots'}
          className={`dialog-tab${activeTab === 'roots' ? ' active' : ''}`}
          onClick={() => setActiveTab('roots')}
        >
          我的文件夹 ({roots.length})
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'advanced'}
          className={`dialog-tab${activeTab === 'advanced' ? ' active' : ''}`}
          onClick={() => {
            setActiveTab('advanced');
            void loadDiagnostics();
          }}
        >
          <SlidersHorizontal size={13} />
          高级与诊断
          {failedCount > 0 && <span className="tab-warn-dot">{failedCount}</span>}
        </button>
      </div>

      {err && <p className="dialog-error">{err}</p>}
      {notice && <p className="dialog-notice">{notice}</p>}

      {activeTab === 'roots' ? (
        <>
          <p className="dialog-lead">
            只会在你选定的文件夹内离线查找资料，所有文件始终保存在本机，不会上传到任何服务器。
          </p>

          {nativePicker ? (
            <div className="picker-hero">
              <button
                type="button"
                className="btn-primary picker-main-btn"
                disabled={busy}
                autoFocus
                onClick={() => void handleNativePickAndAdd()}
              >
                <FolderOpen size={16} />
                <span>{busy ? '正在添加…' : '选择文件夹并自动扫描…'}</span>
              </button>
              <span className="picker-tip">
                也可以直接把电脑里的任意文件夹拖进 LoomLocal 主窗口
              </span>
            </div>
          ) : (
            <form className="root-add-form" onSubmit={handleSubmit}>
              <label htmlFor={inputId} className="sr-only">
                输入文件夹路径
              </label>
              <input
                id={inputId}
                type="text"
                value={pathInput}
                onChange={(e) => setPathInput(e.target.value)}
                placeholder="粘贴文件夹路径（macOS 可在访达选中文件夹后按 ⌥⌘C 复制路径）"
                autoFocus
              />
              <button type="submit" className="btn-primary" disabled={busy || !pathInput.trim()}>
                <FolderPlus size={15} />
                添加文件夹
              </button>
            </form>
          )}

          {nativePicker && (
            <details className="manual-path-details">
              <summary>或手动输入文件夹路径</summary>
              <form className="root-add-form" onSubmit={handleSubmit}>
                <label htmlFor={inputId} className="sr-only">
                  手动输入文件夹路径
                </label>
                <input
                  id={inputId}
                  type="text"
                  value={pathInput}
                  onChange={(e) => setPathInput(e.target.value)}
                  placeholder="/Users/you/Documents/notes"
                />
                <button type="submit" className="btn-secondary" disabled={busy || !pathInput.trim()}>
                  添加
                </button>
              </form>
            </details>
          )}

          <div className="roots-list-wrap">
            <div className="roots-list-bar">
              <span>已纳入搜索的文件夹（{roots.length}）</span>
              <button
                type="button"
                className="btn-ghost"
                onClick={() => void onRescan()}
                disabled={roots.length === 0}
              >
                <RefreshCw size={14} />
                重新扫描全部
              </button>
            </div>

            {roots.length === 0 ? (
              <p className="roots-empty">
                还没有添加文件夹。点击上方按钮选一个存放笔记、PDF、代码或截图的文件夹即可开始。
              </p>
            ) : (
              <ul className="roots-list">
                {roots.map((r) => (
                  <li key={r.id} className="root-row">
                    <div className="root-info">
                      <div className="root-path" title={r.abs_path}>
                        {r.abs_path}
                      </div>
                      <div className="root-sub">
                        上次更新：
                        {r.last_scan_at
                          ? new Date(r.last_scan_at * 1000).toLocaleString('zh-CN')
                          : '正在准备首次扫描'}
                      </div>
                    </div>
                    <div className="root-actions">
                      <button
                        type="button"
                        className="icon-btn"
                        title="重新扫描该文件夹"
                        aria-label="重新扫描该文件夹"
                        onClick={() => void onRescan(r.id)}
                      >
                        <RefreshCw size={15} />
                      </button>
                      <button
                        type="button"
                        className="icon-btn danger"
                        title="移出搜索范围"
                        aria-label="移出搜索范围"
                        onClick={() => void onDeleteRoot(r.id)}
                      >
                        <Trash2 size={15} />
                      </button>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </>
      ) : (
        <div className="diag-panel">
          {health && (
            <div className="engine-meta-grid">
              <div>
                <span className="meta-label">当前语义模型</span>
                <span className="meta-val">{health.embedding.model_id}</span>
              </div>
              <div>
                <span className="meta-label">向量检索引擎</span>
                <span className="meta-val">
                  {health.vec_metadata_filter_supported ? 'sqlite-vec 原生过滤' : 'SQL+NumPy 回退'}
                </span>
              </div>
              <div>
                <span className="meta-label">已整理资料 / 片段</span>
                <span className="meta-val">
                  {health.stats.total_documents} 份 / {health.stats.total_chunks} 段
                </span>
              </div>
              <div>
                <span className="meta-label">自动发现关联</span>
                <span className="meta-val">{health.stats.total_edges} 条</span>
              </div>
            </div>
          )}

          <div className="diag-section">
            <div className="diag-section-title">本地语义模型（切换后后台自动重新整理）</div>
            <ul className="model-list">
              {(diag?.available_models ?? []).map((m) => (
                <li key={m.id} className={`model-row${m.active ? ' is-active' : ''}`}>
                  <div className="model-info">
                    <div className="model-id">
                      {m.id}
                      {m.active && (
                        <span className="active-tag">
                          <Check size={11} /> 当前使用
                        </span>
                      )}
                    </div>
                    <div className="model-sub">{m.label}</div>
                  </div>
                  {!m.active && (
                    <button
                      type="button"
                      className="btn-secondary"
                      disabled={switchingModel !== null}
                      onClick={() => void handleSwitchModel(m.id)}
                    >
                      {switchingModel === m.id ? '切换中…' : '切换'}
                    </button>
                  )}
                </li>
              ))}
            </ul>
          </div>

          <div className="diag-section">
            <div className="diag-section-title">无字图片深度视觉理解（可选 · 仅对接本机 Ollama）</div>
            <div className="model-row">
              <div className="model-info">
                <div className="model-id">
                  {diag?.vision?.enabled ? '已开启本地 VLM 描述' : '默认轻量视觉特征（零额外内存）'}
                </div>
                <div className="model-sub">
                  {diag?.vision?.ollama_probe.reachable
                    ? `已检测到本机 Ollama：${diag.vision.ollama_probe.models.join('、') || '暂无视觉模型'}`
                    : '未检测到本机 Ollama（127.0.0.1:11434），当前自动使用文件名与图片视觉元信息。'}
                </div>
              </div>
              <button
                type="button"
                className="btn-secondary"
                disabled={visionSaving || (!diag?.vision?.enabled && !diag?.vision?.ollama_probe.reachable)}
                onClick={() => void handleToggleVision(!diag?.vision?.enabled)}
              >
                {visionSaving ? '保存中…' : diag?.vision?.enabled ? '关闭' : '开启'}
              </button>
            </div>
          </div>

          <div className="diag-section">
            <div className="diag-section-title">本地 MCP Server（让 AI 编程助手直接检索你的资料库）</div>
            <div className="model-row">
              <div className="model-info">
                <div className="model-id">python -m backend.mcp_server</div>
                <div className="model-sub">
                  提供 loom_search / loom_ask / loom_find_path / loom_find_similar / loom_get_insights / loom_get_document / loom_get_related / loom_list_tags 共 8 个标准 stdio MCP 工具（100% 离线）。
                </div>
              </div>
              <button
                type="button"
                className="btn-secondary"
                onClick={async () => {
                  const mcpCfg = JSON.stringify(
                    {
                      mcpServers: {
                        'loom-local': {
                          command: '.venv/bin/python',
                          args: ['-m', 'backend.mcp_server'],
                        },
                      },
                    },
                    null,
                    2
                  );
                  await navigator.clipboard.writeText(mcpCfg).catch(() => {});
                  setNotice('已复制 MCP 配置片段，可直接粘贴到 MCP 配置文件中。');
                }}
              >
                <Copy size={13} />
                复制配置
              </button>
            </div>
          </div>

          <div className="diag-section">
            <div className="diag-section-title">
              <span>读取失败的文件（{failedCount}）</span>
            </div>
            {!diag || diag.failed_documents.length === 0 ? (
              <p className="roots-empty">所有已扫描文件均正常读取，没有失败记录。</p>
            ) : (
              <ul className="roots-list">
                {diag.failed_documents.map((fd) => (
                  <li key={fd.id} className="root-row">
                    <div className="root-info">
                      <div className="root-path">
                        <AlertTriangle size={12} className="warn-inline" /> {fd.rel_path}
                      </div>
                      <div className="root-sub">{fd.error_msg || '未知解析错误'}</div>
                    </div>
                    <button
                      type="button"
                      className="btn-secondary"
                      disabled={retryingId === fd.id}
                      onClick={() => void handleRetryDoc(fd.id)}
                    >
                      <RotateCcw size={13} />
                      {retryingId === fd.id ? '重试中…' : '重试'}
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      )}
    </dialog>
  );
};
