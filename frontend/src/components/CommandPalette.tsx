import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  FileCode2,
  FileText,
  FolderCog,
  Image as ImageIcon,
  Layers,
  Moon,
  Network,
  Presentation,
  RefreshCw,
  Search,
  Sparkles,
  Sun,
  Upload,
} from 'lucide-react';
import { api } from '../api';
import type { DocumentListItem } from '../types';

export interface CommandAction {
  id: string;
  label: string;
  hint?: string;
  group: '导航与操作' | '直达本地资料';
  icon: React.ReactNode;
  run: () => void;
}

interface CommandPaletteProps {
  open: boolean;
  resolvedTheme: 'light' | 'dark';
  onClose: () => void;
  onSwitchView: (v: 'search' | 'ask' | 'graph' | 'insights') => void;
  onAskQuestion: (q: string) => void;
  onOpenDocument: (docId: number) => void;
  onToggleTheme: () => void;
  onOpenSettings: () => void;
  onRescan: () => void;
  onTriggerFileSearch: () => void;
}

export const CommandPalette: React.FC<CommandPaletteProps> = ({
  open,
  resolvedTheme,
  onClose,
  onSwitchView,
  onAskQuestion,
  onOpenDocument,
  onToggleTheme,
  onOpenSettings,
  onRescan,
  onTriggerFileSearch,
}) => {
  const dlgRef = useRef<HTMLDialogElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [filter, setFilter] = useState('');
  const [docs, setDocs] = useState<DocumentListItem[]>([]);
  const [cursor, setCursor] = useState(0);

  useEffect(() => {
    const dlg = dlgRef.current;
    if (!dlg) return;
    if (open && !dlg.open) {
      setFilter('');
      setCursor(0);
      dlg.showModal();
      window.setTimeout(() => inputRef.current?.focus(), 20);
      api
        .listDocuments()
        .then((res) => setDocs(res.documents))
        .catch(() => setDocs([]));
    } else if (!open && dlg.open) {
      dlg.close();
    }
  }, [open]);

  const items = useMemo<CommandAction[]>(() => {
    const q = filter.trim();
    const low = q.toLowerCase();

    const baseActions: CommandAction[] = [
      ...(q
        ? [
            {
              id: 'ask-direct',
              label: `问知识库：「${q}」`,
              hint: '跨模态溯源综合回答',
              group: '导航与操作' as const,
              icon: <Sparkles size={14} />,
              run: () => {
                onClose();
                onAskQuestion(q);
              },
            },
          ]
        : []),
      {
        id: 'go-search',
        label: '切换到「搜索」视图',
        hint: '混合语义与全文检索',
        group: '导航与操作',
        icon: <Search size={14} />,
        run: () => {
          onClose();
          onSwitchView('search');
        },
      },
      {
        id: 'go-ask',
        label: '切换到「问知识库」Studio',
        hint: '带可点击引用的本地多模态问答',
        group: '导航与操作',
        icon: <Sparkles size={14} />,
        run: () => {
          onClose();
          onSwitchView('ask');
        },
      },
      {
        id: 'go-graph',
        label: '切换到「知识图谱」全景画布',
        hint: '拖拽节点 · 主题星团 · 最短路径',
        group: '导航与操作',
        icon: <Network size={14} />,
        run: () => {
          onClose();
          onSwitchView('graph');
        },
      },
      {
        id: 'go-insights',
        label: '切换到「洞察与时间线」',
        hint: '主题聚类 · 时光河流 · 专题合集',
        group: '导航与操作',
        icon: <Layers size={14} />,
        run: () => {
          onClose();
          onSwitchView('insights');
        },
      },
      {
        id: 'file-search',
        label: '以本地图片 / 文件反向搜索相似资料',
        hint: '免入库内存态解析',
        group: '导航与操作',
        icon: <Upload size={14} />,
        run: () => {
          onClose();
          onSwitchView('search');
          onTriggerFileSearch();
        },
      },
      {
        id: 'toggle-theme',
        label: resolvedTheme === 'dark' ? '切换为浅色主题' : '切换为深色主题',
        group: '导航与操作',
        icon: resolvedTheme === 'dark' ? <Sun size={14} /> : <Moon size={14} />,
        run: () => {
          onClose();
          onToggleTheme();
        },
      },
      {
        id: 'open-settings',
        label: '管理本地文件夹、模型与 MCP Server',
        group: '导航与操作',
        icon: <FolderCog size={14} />,
        run: () => {
          onClose();
          onOpenSettings();
        },
      },
      {
        id: 'rescan-all',
        label: '立即重新扫描全部本地文件夹',
        group: '导航与操作',
        icon: <RefreshCw size={14} />,
        run: () => {
          onClose();
          onRescan();
        },
      },
    ];

    const filteredActions = low
      ? baseActions.filter(
          (a) =>
            a.id === 'ask-direct' ||
            a.label.toLowerCase().includes(low) ||
            (a.hint ?? '').toLowerCase().includes(low)
        )
      : baseActions;

    const matchedDocs: CommandAction[] = docs
      .filter((d) => {
        if (!low) return true;
        return (
          d.file_name.toLowerCase().includes(low) ||
          d.rel_path.toLowerCase().includes(low) ||
          (d.title ?? '').toLowerCase().includes(low) ||
          d.tags.some((t) => t.toLowerCase().includes(low))
        );
      })
      .slice(0, 12)
      .map((d) => ({
        id: `doc-${d.id}`,
        label: d.file_name,
        hint: d.rel_path,
        group: '直达本地资料',
        icon:
          d.modality === 'code' ? (
            <FileCode2 size={14} className="mod-icon mod-code" />
          ) : d.modality === 'image' ? (
            <ImageIcon size={14} className="mod-icon mod-image" />
          ) : d.modality === 'office' ? (
            <Presentation size={14} className="mod-icon mod-office" />
          ) : (
            <FileText size={14} className={`mod-icon mod-${d.modality}`} />
          ),
        run: () => {
          onClose();
          onOpenDocument(d.id);
        },
      }));

    return [...filteredActions, ...matchedDocs];
  }, [
    filter,
    docs,
    resolvedTheme,
    onClose,
    onAskQuestion,
    onSwitchView,
    onOpenDocument,
    onToggleTheme,
    onOpenSettings,
    onRescan,
    onTriggerFileSearch,
  ]);

  useEffect(() => {
    setCursor(0);
  }, [filter]);

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setCursor((c) => (items.length ? (c + 1) % items.length : 0));
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setCursor((c) => (items.length ? (c - 1 + items.length) % items.length : 0));
    } else if (e.key === 'Enter' && items[cursor]) {
      e.preventDefault();
      items[cursor].run();
    }
  };

  return (
    <dialog
      ref={dlgRef}
      className="cmd-palette-dialog"
      aria-label="全局命令面板"
      {...({ closedby: 'any' } as Record<string, string>)}
      onClose={onClose}
      onClick={(e) => {
        if (e.target === dlgRef.current) dlgRef.current?.close();
      }}
    >
      <div className="cmd-palette-box" onKeyDown={handleKeyDown}>
        <div className="cmd-input-row">
          <Search size={16} className="search-icon" />
          <input
            ref={inputRef}
            type="text"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="输入命令、文件名，或直接输入问题问知识库…"
          />
          <kbd className="cmd-kbd">ESC</kbd>
        </div>

        <ul className="cmd-list" role="listbox">
          {items.length === 0 ? (
            <li className="cmd-empty">没有匹配的命令或文件</li>
          ) : (
            items.map((item, idx) => (
              <li key={item.id}>
                <button
                  type="button"
                  role="option"
                  aria-selected={idx === cursor}
                  className={`cmd-item${idx === cursor ? ' is-active' : ''}`}
                  onMouseEnter={() => setCursor(idx)}
                  onClick={() => item.run()}
                >
                  <span className="cmd-item-icon">{item.icon}</span>
                  <span className="cmd-item-label">{item.label}</span>
                  {item.hint && <span className="cmd-item-hint">{item.hint}</span>}
                </button>
              </li>
            ))
          )}
        </ul>
      </div>
    </dialog>
  );
};
